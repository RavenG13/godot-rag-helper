from sentence_transformers import SentenceTransformer
import numpy as np

class embedding_module():
    def __init__(self,embedding_dir,embedding_data=None):
        """
        Args:
            embedding_dir:embedding模型的文件夹位置
            embedding_data:生成embedding的存放位置
        """
        # Load the model
        self.model = SentenceTransformer("./qwen3-embedding")
        # We recommend enabling flash_attention_2 for better acceleration and memory saving,
        # together with setting `padding_side` to "left":
        # model = SentenceTransformer(
        #     "Qwen/Qwen3-Embedding-0.6B",
        #     model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto"},
        #     tokenizer_kwargs={"padding_side": "left"},
        # )
        if embedding_data == None:
            self.embeddings_vectors = None
        else:
            self.embeddings_vectors = np.load(embedding_data)
    def create_embeddings(self,document:list[str],batch_size=2)->np.ndarray:
        """
        根据传入的文档生成embedding
        """
        document_embeddings = []
        batchs = [batch for i in range(0, len(document), batch_size) for batch in [document[i:i+batch_size]]]
        for id,i in enumerate(batchs):
            print(f"process doc batch{id}",end='\r')
            document_embeddings.append(self.model.encode(i))
        self.embeddings_vectors = np.concatenate(document_embeddings,0)
        return self.embeddings_vectors

    def search(self,query:list[str]):
        """
        单次查询
        """
        query_embedding = self.model.encode(query)
        similarity = self.model.similarity(query_embedding,self.embeddings_vectors)
        sort = np.argsort(-similarity)
        return sort[0],similarity[0]
        
