from pymupdf import open
import re 
from typing import List
from pathlib import Path

def extractor_path (pdf_path : str | Path) -> List[str]:
    """This function takes the path of the PDF and returns its paragraphs as array"""
    doc = open(pdf_path)
    paragraph = []
    

    for page in doc :
        blocks = page.get_text("blocks",sort = True)

        for block in blocks:
            text = block[4]
            
            text = text.replace('\r', '').replace('\n', ' ')

            if text :
                paragraph.append(text)

    return paragraph


        

# extractor_path("/Users/durvankur/WORK/RAG_Evaluation_System_With_DeepEval/pdfs/Arctic fox - Wikipedia.pdf")



