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
        按子章节分割文本
        Returns:
            返回两个列表,分别为章节内容，章节标题
        """

        text_with_subchapters = []
        toc = self.toc
        for i in range(len(toc)-1):
            level = toc[i][0]
            if level == 0: 
                continue
            title = toc[i][1]
            start_page = toc[i][2]
            end_page = toc[i+1][2]
            subchapter_text = ""
            for j in range(start_page,end_page):
                subchapter_text += self.page_text[j]
            text_with_subchapters.append((title,subchapter_text))
        self.text_with_subchapters = text_with_subchapters
        return text_with_subchapters
    
    def get_text_seperate(self):
        if self.text_with_subchapters == None:
            self.split_text_by_subchapters()
        texts = []
        titles = []
        for i in self.text_with_subchapters:
            texts.append(i[1])
            titles.append(i[0])
        return texts,titles
def main():
    pdf = pdf_reader("book/固体物理学 (黄昆) (Z-Library).pdf")
    print(pdf.split_text_by_subchapters()[1][0])

if __name__ =="__main__":
    main()