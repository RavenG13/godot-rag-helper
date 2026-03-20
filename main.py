from embedding import *
from pdf_reader import *
from reranker import *
from epub_reader import *

class AskSystem():
    def __init__(self,doc:list[str],embedding_dir="/root/RAG/qwen3-embedding",embedding_file = None,reranker_dir = None):
        self.embedding_module = embedding_module(embedding_dir,embedding_file)
        self.doc = doc
        if reranker_dir != None:
            self.reranker = QwenReranker(reranker_dir)
        else:
            self.reranker = QwenReranker()
        if embedding_file == None:
            embeddings = self.embedding_module.create_embeddings(doc,3)
            doc_name = input("请输入你的embedding文件名: ")
            np.save(doc_name+".npy",embeddings)
        

    def ask(self,queries:str):
        sort,similarity = self.embedding_module.search([queries])
        doc = np.array(self.doc)[sort][:10]
        scores = self.reranker.reranker_with_batch(queries,doc)
        scores = [j for i in scores for j in i]
        return scores

def test_pdf():
    texts,titles = pdf.get_text_seperate()
    # embeddings = embedding_mod.create_embeddings(texts,10)
    sort,similarity = embedding_mod.search(["什么是半导体"])
    doc = np.array(texts)[sort][:10]
    titles = np.array(titles)[sort][:10]
    reranker = QwenReranker()

    scores = reranker.reranker_with_batch("什么是半导体",doc)
    scores = [j for i in scores for j in i]
    print(scores)
    print(titles)
    
def main():
    processor = EpubChunkProcessor("book/GodotEngine.epub")
    chunks = processor.process_epub()
    print(f"总共得到 {len(chunks)} 个语义块")
    ask = AskSystem(chunks,"qwen3-embedding",None,"qwen3-reranker")
    print(ask.ask("3维空间应该怎么移动摄像机"))

if __name__=="__main__":
    main()