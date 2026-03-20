import fitz  # PyMuPDF

class pdf_reader():
    def __init__(self,pdf_dir):
        pdf_file = fitz.open(pdf_dir)
        self.metadata = pdf_file.metadata
        self.toc = pdf_file.get_toc()
        self.page_text = []
        self.text_with_subchapters = None
        for page_num in range(pdf_file.page_count):
            page = pdf_file[page_num]  # 获取页面对象
            # 提取页面文本
            text = page.get_text()
            self.page_text.append(text)
    def get_name(self):
        """
        返回图书名字
        """
        return self.metadata.get('title', '')


    def split_text_by_subchapters(self):
        """
        警告:内部函数,请调用get_text_seperate()以获取分割结果
        """

        text_with_subchapters = []
        toc = self.toc
        for i in range(len(toc)-1):
            level = toc[i][0]
            if level == 0: 
                continue
            title = toc[i][1]
            end_title = toc[i+1][1]
            start_page = toc[i][2] - 1  # PDF页面索引从1开始，转换为从0开始的索引
            end_page = toc[i+1][2] - 1  # 同样转换为从0开始的索引
            
            # 处理起始页和结束页相同的情况
            if start_page >= len(self.page_text):
                # 如果起始页超出范围，则跳过
                continue
                
            subchapter_text = ""
            # 使用正确的页面范围，确保包含起始页，并防止超出页面总数
            for j in range(start_page, min(end_page + 1, len(self.page_text))):
                subchapter_text += self.page_text[j]

            start_title_index = subchapter_text.find(title)
            end_title_index = subchapter_text.find(end_title)
            subchapter_text = subchapter_text[start_title_index:end_title_index]

            text_with_subchapters.append((title,subchapter_text))
        self.text_with_subchapters = text_with_subchapters
        return text_with_subchapters
    def get_text_seperate(self):
        """
        按章节分割文本
        Returns:
            返回两个列表，分别为章节内容，章节标题
        """
        if self.text_with_subchapters == None:
            self.split_text_by_subchapters()
        texts = []
        titles = []
        for i in self.text_with_subchapters:
            texts.append(i[1])
            titles.append(i[0])
        return texts,titles
    def get_doc_list(self):
        if self.text_with_subchapters == None:
            self.split_text_by_subchapters()
        
        return [i[1] for i in self.text_with_subchapters]
def main():
    pdf = pdf_reader("book/vulkan_tutorial_en.pdf")
    data = pdf.get_text_seperate()
    
    print(data[1])
    print(data[1][9])
    print(data[0][9])

if __name__ =="__main__":
    main()