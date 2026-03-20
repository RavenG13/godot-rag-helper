import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
import numpy as np
from typing import List, Union, Optional, Tuple


class QwenReranker:
    """
    Qwen模型的重排序器，用于评估文档与查询的相关性。
    
    该模型基于Qwen架构，通过判断文档是否满足查询需求，返回相关性分数。
    """
    
    def __init__(
        self, 
        model_path: str = "Qwen/Qwen3-Reranker-0.6B",
        device: Optional[str] = None,
        use_flash_attention: bool = False,
        torch_dtype: torch.dtype = torch.float16,
        max_length: int = 8192
    ):
        """
        初始化Qwen重排序器。
        
        Args:
            model_path: 模型路径或名称
            device: 运行设备，如果为None则自动选择
            use_flash_attention: 是否使用flash attention加速
            torch_dtype: 模型数据类型
            max_length: 最大输入长度
        """
        self.max_length = max_length
        
        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # 加载tokenizer（注意padding_side需要为left）
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            padding_side='left'
        )
        
        # 加载模型
        model_kwargs = {"torch_dtype": torch_dtype}
        if use_flash_attention and self.device.type == "cuda":
            model_kwargs["attn_implementation"] = "flash_attention_2"
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            **model_kwargs
        ).to(self.device).eval()
        
        # 获取特殊token的id
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        
        # 检查token是否正确获取
        if self.token_false_id is None or self.token_true_id is None:
            raise ValueError("无法找到'no'或'yes'的token id")
        
        # 构建提示模板
        self._setup_prompt_templates()
        
        print(f"模型加载完成，运行设备: {self.device}")
        print(f"特殊token - 'yes' id: {self.token_true_id}, 'no' id: {self.token_false_id}")
    
    def _setup_prompt_templates(self):
        """设置提示模板的前缀和后缀token"""
        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
    
    def format_instruction(
        self, 
        instruction: Optional[str], 
        query: str, 
        document: str
    ) -> str:
        """
        格式化指令、查询和文档为模型输入格式。
        
        Args:
            instruction: 指令文本，如果为None则使用默认指令
            query: 查询文本
            document: 文档文本
            
        Returns:
            格式化后的输入文本
        """
        if instruction is None:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        
        return "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction,
            query=query, 
            doc=document
        )
    
    def _process_inputs(self, pairs: List[str]) -> dict:
        """
        处理输入文本，添加前缀后缀并进行padding。
        
        Args:
            pairs: 格式化后的输入文本列表
            
        Returns:
            处理后的模型输入
        """
        # 初始tokenization（不padding）
        inputs = self.tokenizer(
            pairs, 
            padding=False, 
            truncation='longest_first',
            return_attention_mask=False, 
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        
        # 添加前缀和后缀token
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        
        # padding
        inputs = self.tokenizer.pad(
            inputs, 
            padding=True, 
            return_tensors="pt", 
            max_length=self.max_length
        )
        
        # 移动到设备
        for key in inputs:
            inputs[key] = inputs[key].to(self.device)
        
        return inputs
    
    @torch.no_grad()
    def _compute_logits(self, inputs: dict) -> List[float]:
        """
        计算模型输出的相关性分数。
        
        Args:
            inputs: 模型输入
            
        Returns:
            相关性分数列表
        """
        # 前向传播
        batch_scores = self.model(**inputs).logits[:, -1, :]
        
        # 提取yes/no对应的logits
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        
        # 堆叠并计算softmax
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        
        # 返回yes的概率
        scores = batch_scores[:, 1].exp().tolist()
        
        return scores
    
    def rerank(
        self, 
        query: Union[str, List[str]], 
        documents: Union[str, List[str]],
        instruction: Optional[str] = None,
        batch_size: int = 32
    ) -> Union[float, List[float], List[Tuple[str, float]]]:
        """
        对查询和文档对进行重排序评分。
        
        Args:
            query: 单个查询字符串或查询列表
            documents: 单个文档字符串或文档列表
            instruction: 指令文本，如果为None则使用默认指令
            batch_size: 批处理大小
            
        Returns:
            - 如果输入是单个查询和单个文档：返回单个分数
            - 如果输入是单个查询和多个文档：返回分数列表
            - 如果输入是多个查询和多个文档：返回(文档, 分数)元组列表
            
        Examples:
            >>> reranker = QwenReranker()
            >>> # 单个查询和文档
            >>> score = reranker.rerank("What is AI?", "AI is artificial intelligence")
            
            >>> # 单个查询，多个文档
            >>> scores = reranker.rerank("What is AI?", [doc1, doc2, doc3])
            
            >>> # 多个查询和文档对
            >>> results = reranker.rerank([query1, query2], [doc1, doc2])
        """
        # 处理输入类型
        is_single_query = isinstance(query, str)
        is_single_doc = isinstance(documents, str)
        
        if is_single_query and is_single_doc:
            # 单个查询和单个文档
            queries = [query]
            docs = [documents]
        elif is_single_query and not is_single_doc:
            # 单个查询，多个文档
            queries = [query] * len(documents)
            docs = documents
        else:
            # 多个查询和文档
            queries = query
            docs = documents
        
        if len(queries) != len(docs):
            raise ValueError(f"查询数量({len(queries)})必须等于文档数量({len(docs)})")
        
        # 批量处理
        all_scores = []
        
        for i in range(0, len(queries), batch_size):
            batch_queries = queries[i:i+batch_size]
            batch_docs = docs[i:i+batch_size]
            
            # 格式化输入
            pairs = [
                self.format_instruction(instruction, q, d) 
                for q, d in zip(batch_queries, batch_docs)
            ]
            
            # 处理输入
            inputs = self._process_inputs(pairs)
            
            # 计算分数
            batch_scores = self._compute_logits(inputs)
            all_scores.extend(batch_scores)
        
        # 根据输入类型返回结果
        if is_single_query and is_single_doc:
            return all_scores[0]
        elif is_single_query and not is_single_doc:
            return all_scores
        else:
            # 返回文档和分数的配对
            return list(zip(docs, all_scores))
    
    def rerank_with_indices(
        self,
        query: str,
        documents: List[str],
        instruction: Optional[str] = None,
        top_k: Optional[int] = None,
        return_scores: bool = True
    ) -> Union[List[int], List[Tuple[int, float]]]:
        """
        对文档列表进行重排序，返回排序后的索引。
        
        Args:
            query: 查询字符串
            documents: 文档列表
            instruction: 指令文本
            top_k: 返回前k个结果，如果为None则返回全部
            return_scores: 是否同时返回分数
            
        Returns:
            如果return_scores=False：返回排序后的索引列表
            如果return_scores=True：返回(索引, 分数)元组列表
        """
        # 获取所有分数
        scores = self.rerank(query, documents, instruction)
        
        # 创建索引分数对并排序
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        
        if top_k is not None:
            indexed_scores = indexed_scores[:top_k]
        
        if return_scores:
            return indexed_scores
        else:
            return [idx for idx, _ in indexed_scores]
    
    def __call__(
        self,
        query: Union[str, List[str]],
        documents: Union[str, List[str]],
        instruction: Optional[str] = None
    ) -> Union[float, List[float], List[Tuple[str, float]]]:
        """
        使实例可以像函数一样调用，等同于rerank方法。
        """
        return self.rerank(query, documents, instruction)

    def reranker_with_batch(
        self,
        query: Union[str, List[str]],
        documents: Union[str, List[str]],
        batch_size = 2):
        scores = []
        batchs = [batch for i in range(0, len(documents), batch_size) for batch in [documents[i:i+batch_size]]]
        for i in batchs:
            scores.append(self.rerank(query,i))
        return scores

import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
import numpy as np
from typing import List, Union, Optional, Tuple


class QwenReranker:
    """
    Qwen模型的重排序器，用于评估文档与查询的相关性。
    
    该模型基于Qwen架构，通过判断文档是否满足查询需求，返回相关性分数。
    """
    
    def __init__(
        self, 
        model_path: str = "/root/RAG/qwen3-reranker",
        device: Optional[str] = None,
        use_flash_attention: bool = False,
        torch_dtype: torch.dtype = torch.float16,
        max_length: int = 8192
    ):
        """
        初始化Qwen重排序器。
        
        Args:
            model_path: 模型路径或名称
            device: 运行设备，如果为None则自动选择
            use_flash_attention: 是否使用flash attention加速
            torch_dtype: 模型数据类型
            max_length: 最大输入长度
        """
        self.max_length = max_length
        
        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # 加载tokenizer（注意padding_side需要为left）
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            padding_side='left'
        )
        
        # 加载模型
        model_kwargs = {"torch_dtype": torch_dtype}
        if use_flash_attention and self.device.type == "cuda":
            model_kwargs["attn_implementation"] = "flash_attention_2"
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            **model_kwargs
        ).to(self.device).eval()
        
        # 获取特殊token的id
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        
        # 检查token是否正确获取
        if self.token_false_id is None or self.token_true_id is None:
            raise ValueError("无法找到'no'或'yes'的token id")
        
        # 构建提示模板
        self._setup_prompt_templates()
        
        print(f"模型加载完成，运行设备: {self.device}")
        print(f"特殊token - 'yes' id: {self.token_true_id}, 'no' id: {self.token_false_id}")
    
    def _setup_prompt_templates(self):
        """设置提示模板的前缀和后缀token"""
        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
    
    def format_instruction(
        self, 
        instruction: Optional[str], 
        query: str, 
        document: str
    ) -> str:
        """
        格式化指令、查询和文档为模型输入格式。
        
        Args:
            instruction: 指令文本，如果为None则使用默认指令
            query: 查询文本
            document: 文档文本
            
        Returns:
            格式化后的输入文本
        """
        if instruction is None:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        
        return "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction,
            query=query, 
            doc=document
        )
    
    def _process_inputs(self, pairs: List[str]) -> dict:
        """
        处理输入文本，添加前缀后缀并进行padding。
        
        Args:
            pairs: 格式化后的输入文本列表
            
        Returns:
            处理后的模型输入
        """
        # 初始tokenization（不padding）
        inputs = self.tokenizer(
            pairs, 
            padding=False, 
            truncation='longest_first',
            return_attention_mask=False, 
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        
        # 添加前缀和后缀token
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        
        # padding
        inputs = self.tokenizer.pad(
            inputs, 
            padding=True, 
            return_tensors="pt", 
            max_length=self.max_length
        )
        
        # 移动到设备
        for key in inputs:
            inputs[key] = inputs[key].to(self.device)
        
        return inputs
    
    @torch.no_grad()
    def _compute_logits(self, inputs: dict) -> List[float]:
        """
        计算模型输出的相关性分数。
        
        Args:
            inputs: 模型输入
            
        Returns:
            相关性分数列表
        """
        # 前向传播
        batch_scores = self.model(**inputs).logits[:, -1, :]
        
        # 提取yes/no对应的logits
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        
        # 堆叠并计算softmax
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        
        # 返回yes的概率
        scores = batch_scores[:, 1].exp().tolist()
        
        return scores
    
    def rerank(
        self, 
        query: Union[str, List[str]], 
        documents: Union[str, List[str]],
        instruction: Optional[str] = None,
        batch_size: int = 32
    ) -> Union[float, List[float], List[Tuple[str, float]]]:
        """
        对查询和文档对进行重排序评分。
        
        Args:
            query: 单个查询字符串或查询列表
            documents: 单个文档字符串或文档列表
            instruction: 指令文本，如果为None则使用默认指令
            batch_size: 批处理大小
            
        Returns:
            - 如果输入是单个查询和单个文档：返回单个分数
            - 如果输入是单个查询和多个文档：返回分数列表
            - 如果输入是多个查询和多个文档：返回(文档, 分数)元组列表
            
        Examples:
            >>> reranker = QwenReranker()
            >>> # 单个查询和文档
            >>> score = reranker.rerank("What is AI?", "AI is artificial intelligence")
            
            >>> # 单个查询，多个文档
            >>> scores = reranker.rerank("What is AI?", [doc1, doc2, doc3])
            
            >>> # 多个查询和文档对
            >>> results = reranker.rerank([query1, query2], [doc1, doc2])
        """
        # 处理输入类型
        is_single_query = isinstance(query, str)
        is_single_doc = isinstance(documents, str)
        
        if is_single_query and is_single_doc:
            # 单个查询和单个文档
            queries = [query]
            docs = [documents]
        elif is_single_query and not is_single_doc:
            # 单个查询，多个文档
            queries = [query] * len(documents)
            docs = documents
        else:
            # 多个查询和文档
            queries = query
            docs = documents
        
        if len(queries) != len(docs):
            raise ValueError(f"查询数量({len(queries)})必须等于文档数量({len(docs)})")
        
        # 批量处理
        all_scores = []
        
        for i in range(0, len(queries), batch_size):
            batch_queries = queries[i:i+batch_size]
            batch_docs = docs[i:i+batch_size]
            
            # 格式化输入
            pairs = [
                self.format_instruction(instruction, q, d) 
                for q, d in zip(batch_queries, batch_docs)
            ]
            
            # 处理输入
            inputs = self._process_inputs(pairs)
            
            # 计算分数
            batch_scores = self._compute_logits(inputs)
            all_scores.extend(batch_scores)
        
        # 根据输入类型返回结果
        if is_single_query and is_single_doc:
            return all_scores[0]
        elif is_single_query and not is_single_doc:
            return all_scores
        else:
            # 返回文档和分数的配对
            return list(zip(docs, all_scores))
    
    def rerank_with_indices(
        self,
        query: str,
        documents: List[str],
        instruction: Optional[str] = None,
        top_k: Optional[int] = None,
        return_scores: bool = True
    ) -> Union[List[int], List[Tuple[int, float]]]:
        """
        对文档列表进行重排序，返回排序后的索引。
        
        Args:
            query: 查询字符串
            documents: 文档列表
            instruction: 指令文本
            top_k: 返回前k个结果，如果为None则返回全部
            return_scores: 是否同时返回分数
            
        Returns:
            如果return_scores=False：返回排序后的索引列表
            如果return_scores=True：返回(索引, 分数)元组列表
        """
        # 获取所有分数
        scores = self.rerank(query, documents, instruction)
        
        # 创建索引分数对并排序
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        
        if top_k is not None:
            indexed_scores = indexed_scores[:top_k]
        
        if return_scores:
            return indexed_scores
        else:
            return [idx for idx, _ in indexed_scores]
    
    def __call__(
        self,
        query: Union[str, List[str]],
        documents: Union[str, List[str]],
        instruction: Optional[str] = None
    ) -> Union[float, List[float], List[Tuple[str, float]]]:
        """
        使实例可以像函数一样调用，等同于rerank方法。
        """
        return self.rerank(query, documents, instruction)

    def reranker_with_batch(
        self,
        query: Union[str, List[str]],
        documents: Union[str, List[str]],
        batch_size = 2):
        scores = []
        batchs = [batch for i in range(0, len(documents), batch_size) for batch in [documents[i:i+batch_size]]]
        for i in batchs:
            scores.append(self.rerank(query,i))
        return scores
