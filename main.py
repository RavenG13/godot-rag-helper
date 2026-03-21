from embedding import *
from pdf_reader import *
from reranker import *
from epub_reader import *
import json
from openai import OpenAI

class AskSystem:
    def __init__(self, embedding_dir="./qwen3-embedding", reranker_dir="qwen3-reranker"):
        """初始化核心组件"""
        self.embedding_module = embedding_module(embedding_dir)
        self.reranker = QwenReranker(reranker_dir)
        self.doc = None
        self.embeddings = None
    
    def load_from_preprocessed(self, split_doc_path, embedding_path):
        """从预处理文件加载（快速模式）"""
        with open(split_doc_path, 'r', encoding='utf-8') as f:
            self.doc = json.load(f)
        self.embeddings = np.load(embedding_path)
        self.embedding_module.embeddings_vectors = self.embeddings
        print(f"已加载 {len(self.doc)} 个文档块")
        return self
    
    def build_from_documents(self, doc, save_name="rag_data"):
        """从原始文档构建（首次运行）"""
        self.doc = doc
        
        # 生成嵌入向量
        print("正在生成嵌入向量...")
        self.embeddings = self.embedding_module.create_embeddings(doc, 1)
        
        # 保存预处理结果
        np.save(f'{save_name}_embedding.npy', self.embeddings)
        with open(f'{save_name}_split.json', 'w', encoding='utf-8') as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        print(f"预处理结果已保存到 {save_name}_embedding.npy 和 {save_name}_split.json")
        return self
    
    def ask(self, query, top_k_retrieve=10, top_k_final=5):
        """查询接口"""
        # 检索
        indices, similarities = self.embedding_module.search([query])
        candidates = [self.doc[i] for i in indices[:top_k_retrieve]]
        
        # 重排序
        scores = self.reranker.reranker_with_batch(query, candidates)
        scores = [j for i in scores for j in i]
        
        # 排序
        sorted_indices = np.argsort(-np.array(scores))
        sorted_docs = [candidates[i] for i in sorted_indices]
        
        return sorted_docs[:top_k_final]


    
def llm_chat():
    # 方式1：首次运行，处理原始文档
    # epub = EpubChunkProcessor("book/GodotEngine.epub")
    # text = epub.get_doc_list()
    # ask = AskSystem().build_from_documents(text, save_name="godot")
    
    # 方式2：后续运行，快速加载
    ask = AskSystem().load_from_preprocessed("godot_split.json", "godot_embedding.npy")
    
    # 查询
    docs = ask.ask("how to build my environment")
    
    # 构建上下文
    context = "\n\n".join([f"[文档{i+1}] {doc}" for i, doc in enumerate(docs)])
    
    # LLM 调用
    client = OpenAI(
        api_key="your_api_key",
        base_url="https://api.siliconflow.cn/v1"
    )
    
    response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3.2",
        messages=[
            {"role": "system", "content": "你是 Godot 引擎的技术助手，请基于提供的文档内容回答问题。"},
            {"role": "user", "content": f"问题：how to build my environment\n\n参考文档：\n{context}"}
        ],
        stream=True
    )
    
    # 流式输出到控制台和文件
    with open('output.md', 'w', encoding='utf-8') as f:
        for chunk in response:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                print(content, end="", flush=True)
                f.write(content)
                f.flush()
llm_chat()