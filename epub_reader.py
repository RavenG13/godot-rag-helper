import re
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup

class EpubChunkProcessor:
    """EPUB文档分块处理器，用于将电子书按标题层级分割成语义块"""
    
    def __init__(self, epub_path=None):
        """
        初始化EPUB分块处理器。
        
        Args:
            epub_path: EPUB文件路径，可选，也可以在调用时指定
        """
        self.epub_path = epub_path
        self.book = epub.read_epub(epub_path)
        self.all_chunks = []
        
    
    def _get_spine_documents(self):
        """
        按 spine 顺序返回 (文档项, 是否线性) 的列表。
        
        Returns:
            list: 包含(文档项, 是否线性)元组的列表
        """
        docs = []
        for item_id, linear in self.book.spine:
            # 根据 item_id 查找对应的文档项
            for item in self.book.get_items():
                if item.id == item_id and item.get_type() == ebooklib.ITEM_DOCUMENT:
                    docs.append((item, linear))
                    break
        return docs
    
    @staticmethod
    def _extract_heading_level(tag_name):
        """
        将 h1~h6 转换为数字层级（h1->1, h2->2,...）。
        
        Args:
            tag_name: HTML标签名
            
        Returns:
            int or None: 标题层级，非标题返回None
        """
        m = re.match(r'h([1-6])', tag_name, re.I)
        return int(m.group(1)) if m else None
    
    @staticmethod
    def _split_document_by_headings(soup):
        """
        将文档按标题分割成多个块。
        
        Args:
            soup: BeautifulSoup解析后的文档对象
            
        Returns:
            list: 每个元素为 {'title': 标题文本, 'level': 层级, 'content': 内容文本}
        """
        chunks = []
        current_title = None
        current_level = None
        current_content = []
        
        # 遍历所有元素，只关心标题和段落/文本块
        for elem in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'div', 'section']):
            level = EpubChunkProcessor._extract_heading_level(elem.name)
            if level is not None:
                # 遇到标题：保存上一个块（如果有）
                if current_title is not None:
                    chunks.append({
                        'title': current_title,
                        'level': current_level,
                        'content': '\n'.join(current_content).strip()
                    })
                # 开始新块
                current_title = elem.get_text(strip=True)
                current_level = level
                current_content = []
            else:
                # 非标题元素，提取文本（如果有）
                text = elem.get_text(strip=True)
                if text:
                    current_content.append(text)
        
        # 处理最后一个块
        if current_title is not None and current_content:
            chunks.append({
                'title': current_title,
                'level': current_level,
                'content': '\n'.join(current_content).strip()
            })
        return chunks
    
    def process_epub(self, skip_non_linear=True, verbose=True):
        """
        处理EPUB文件，将其分割成语义块。
        
        Args:
            skip_non_linear: 是否跳过非线性文档（如封面）
            verbose: 是否打印处理信息
            
        Returns:
            list: 包含所有语义块的列表，每个块包含标题、层级、内容和来源
        """

        self.all_chunks = []
        doc_index = 0
        
        # 获取并处理所有文档
        for doc_item, linear in self._get_spine_documents():
            if skip_non_linear and linear != 'yes':
                continue  # 跳过非线性文档（如封面）
            
            doc_index += 1
            
            # 解析文档内容
            soup = BeautifulSoup(doc_item.get_content(), 'html.parser')
            
            # 移除 script/style 等干扰元素
            for tag in soup(['script', 'style', 'nav']):
                tag.decompose()
            
            # 按标题分割
            chunks = self._split_document_by_headings(soup)
            
            if not chunks:
                # 如果文档内没有标题，整个文档作为一个块
                text = soup.get_text(separator='\n', strip=True)
                if text:
                    self.all_chunks.append({
                        'title': f'Section_{doc_index}',
                        'level': 0,
                        'content': text,
                        'source': doc_item.get_name()
                    })
            else:
                for c in chunks:
                    c['source'] = doc_item.get_name()
                    self.all_chunks.append(c)
            
            if verbose:
                print(f'处理文档 {doc_index}: {doc_item.get_name()}，得到 {len(chunks) if chunks else 1} 个块')
        
        return self.all_chunks
    def get_doc_list(self):
        """
        获取处理后的文档列表，直接用于向量数据库的建立。
        
        """
        if not self.all_chunks:
            self.process_epub()
        list = [f"title:{chunk['title']},context:{chunk['content']}" for chunk in self.all_chunks]

        return list

    def get_chunks(self):
        """
        获取处理后的所有语义块。
        
        Returns:
            list: 包含所有语义块的列表，语义块的格式为标题、层级、内容和来源
        """
        return self.all_chunks
    
    def get_chunks_by_source(self, source_name):
        """
        根据来源文件名获取语义块。
        
        Args:
            source_name: 来源文件名
            
        Returns:
            list: 匹配的语义块列表
        """
        return [chunk for chunk in self.all_chunks if chunk.get('source') == source_name]
    
    def get_chunks_by_level(self, level):
        """
        根据标题层级获取语义块。
        
        Args:
            level: 标题层级（1-6，0表示无标题块）
            
        Returns:
            list: 匹配的语义块列表
        """
        return [chunk for chunk in self.all_chunks if chunk.get('level') == level]
    
    def get_chunks_summary(self):
        """
        获取语义块统计信息。
        
        Returns:
            dict: 包含块数量、按层级分布等统计信息
        """
        if not self.all_chunks:
            return {'total': 0, 'by_level': {}}
        
        by_level = {}
        for chunk in self.all_chunks:
            level = chunk.get('level', 0)
            by_level[level] = by_level.get(level, 0) + 1
        
        return {
            'total': len(self.all_chunks),
            'by_level': by_level,
            'sources': list(set(chunk.get('source') for chunk in self.all_chunks))
        }
    



# 使用示例
if __name__ == "__main__":
    # 方式1：直接指定路径处理
    processor = EpubChunkProcessor("book/GodotEngine.epub")
    chunks = processor.process_epub()
    print(f"总共得到 {len(chunks)} 个语义块")
    
    # 查看统计信息
    stats = processor.get_chunks_summary()
    print(f"按层级分布: {stats['by_level']}")
    print(chunks[0]['source'])
