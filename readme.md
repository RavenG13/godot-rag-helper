# Godot RAG Helper

基于 RAG (Retrieval-Augmented Generation) 技术的 Godot 引擎文档问答助手。

## 功能特点

- 📚 **多格式文档支持**：支持 EPUB、PDF 等格式文档解析
- 🔍 **智能检索**：使用 Qwen3-Embedding 模型进行语义检索
- 🎯 **精准重排序**：使用 Qwen3-Reranker 模型优化结果相关性
- 🤖 **LLM 问答**：集成 DeepSeek-V3.2 生成高质量回答
- 💾 **预处理缓存**：首次处理后自动保存嵌入向量，后续秒级加载

## 项目结构

```
godot-rag-helper/
├── embedding.py      # 嵌入向量生成和检索
├── reranker.py       # 结果重排序
├── epub_reader.py    # EPUB 文档解析
├── pdf_reader.py     # PDF 文档解析
├── main.py           # 主程序入口
├── requirements.txt  # 依赖列表
└── README.md         # 说明文档
```

## 快速开始

### 环境安装

```bash
# 克隆仓库
git clone https://github.com/RavenG13/godot-rag-helper.git
cd godot-rag-helper

# 安装依赖
pip install -r requirements.txt
```

### 首次运行（处理文档）

```python
from main import AskSystem
from epub_reader import EpubChunkProcessor

# 1. 解析文档
processor = EpubChunkProcessor("book/GodotEngine.epub")
doc_chunks = processor.get_doc_list()  # 获取文本块列表

# 2. 构建 RAG 系统
ask = AskSystem(
    embedding_dir="./qwen3-embedding",
    reranker_dir="qwen3-reranker"
).build_from_documents(doc_chunks, save_name="godot")

# 3. 查询测试
results = ask.ask("how to create a 3D scene")
print(results)
```

### 后续运行（快速加载）

```python
# 直接加载预处理结果，无需重新处理文档
ask = AskSystem().load_from_preprocessed("godot_split.json", "godot_embedding.npy")

# 执行查询
docs = ask.ask("how to use Navigation3D")
```

### 完整问答示例

```python
from main import AskSystem, llm_chat

# 初始化
ask = AskSystem().load_from_preprocessed("godot_split.json", "godot_embedding.npy")

# 查询并生成答案
llm_chat()  # 会输出到控制台并保存到 output.txt
```

## 配置说明

### 修改 API Key

编辑 `main.py` 中的 `llm_chat()` 函数：

```python
client = OpenAI(
    api_key="your-api-key-here",  # 替换为你的 API Key
    base_url="https://api.siliconflow.cn/v1"
)
```

### 调整检索参数

在 `AskSystem.ask()` 方法中：

```python
def ask(self, query, top_k_retrieve=10, top_k_final=5):
    # top_k_retrieve: 检索召回数量
    # top_k_final: 最终返回数量
    ...
```

