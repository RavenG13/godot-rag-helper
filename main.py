from embedding import *
from pdf_reader import *
from reranker import *
from epub_reader import *
import json
from openai import OpenAI

class AskSystem():
    def __init__(self,doc:list[str],embedding_dir="Qwen/Qwen3-Embedding-0.6B",embedding_vectors_dir = None,split_doc = None,reranker_dir = None):
        self.doc = doc
        embedding_vectors = None
        if embedding_vectors_dir != None:
            loaded_data = np.load(embedding_vectors_dir)
            embedding_vectors = loaded_data
        
        if split_doc != None:
            with open(split_doc, 'r', encoding='utf-8') as f:
                self.doc = json.load(f)


        self.embedding_module = embedding_module(embedding_dir)
        self.embedding_module.embeddings_vectors = embedding_vectors
        if reranker_dir != None:
            self.reranker = QwenReranker(reranker_dir)
        else:
            self.reranker = QwenReranker()

        if embedding_vectors_dir == None:
            embeddings = self.embedding_module.create_embeddings(doc,1)

            doc_name = input("请输入你的embedding文件名: ")

            # 创建结构化数组
            np.save(f'{doc_name}_embedding.npy', embeddings)
            with open(f'{doc_name}_split.json', 'w', encoding='utf-8') as f:
                json.dump(doc, f, ensure_ascii=False, indent=2)

    def ask(self,queries:str):

        print("正在查找")
        sort,similarity = self.embedding_module.search([queries])
        result = []
        for i in sort[0:10]:
            result.append(self.doc[i])
        doc = result
        print(f"已查找{len(doc)}份数据")

        print("正在重排序")
        scores = self.reranker.reranker_with_batch(queries,doc)
        print("排序完成")

        scores = [j for i in scores for j in i]
        sort = np.argsort(-1*np.array(scores))
        result = []
        for i in sort:
            result.append(doc[i])
        doc = result

        scores = np.array(scores)[sort]
        answers = []
        for i in range(len(doc)):
            if (len(answers)<5): 
                answers.append(doc[i])
            else:
                break
        return answers


    
def main():
    # processor = EpubChunkProcessor("book/GodotEngine.epub")
    # chunks = processor.process_epub()
    # print(f"总共得到 {len(chunks)} 个语义块")
    # doc = ["title:"+i['title']+',content:'+i['content'] for i in chunks]
    ## 生成向量数据库
    # ask = AskSystem(doc = doc,embedding_dir='/root/RAG/qwen3-embedding',reranker_dir='/root/RAG/qwen3-reranker')
    ask = AskSystem(doc=None,embedding_dir='./qwen3-embedding',reranker_dir='./qwen3-reranker',split_doc='godot_split.json',embedding_vectors_dir='godot_embedding.npy')
    answers = ask.ask("how to move a player")
    for i in answers:
        print(i)

def llm_chat():
    
    pdf = pdf_reader("book/vulkan_tutorial_en.pdf")
    text,title = pdf.get_text_seperate()

    ask_ = AskSystem(doc=text,embedding_dir="./qwen3-embedding",reranker_dir="qwen3-reranker")
                        # split_doc="solid physics_split.json",embedding_vectors_dir="solid physics_embedding.npy")
    doc = ask_.ask("how to build my environment")
    x = ""
    text = [x+i for i in doc]
    print(text)
    client = OpenAI(
        api_key="Your siliconflow API Key",
        base_url="https://api.siliconflow.cn/v1"
    )
    response = client.chat.completions.create(
        model="Pro/deepseek-ai/DeepSeek-V3.2",
        messages=[
            {"role": "system", "content": "这是从文档中查找出来的内容，用更美化的方式输出内容："},
            {"role": "user", "content": f"{text}"}
        ],
        stream=True
    )
    
    with open('output.txt', 'w', encoding='utf-8') as f:
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                content = chunk.choices[0].delta.content
                # 同时输出到控制台和文件
                print(content, end="", flush=True)
                f.write(content)
                f.flush()  # 立即写入文件
    

if __name__=="__main__":
    # main()
    llm_chat()