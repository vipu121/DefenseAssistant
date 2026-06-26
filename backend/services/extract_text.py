from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc import TextItem, SectionHeaderItem, TableItem
import json, fitz, os


class ExtractText:

    def __init__(self, document, target, start_page=1):
        self.document_path = document
        self.target_path = target
        self.start_page = start_page

        # LOAD EXISTING DATA (IMPORTANT)
        self.items = self.load_existing()

    # -------------------------
    def load_existing(self):
        if os.path.exists(self.target_path):
            with open(self.target_path, "r", encoding="utf-8") as f:
                try:
                    items = json.load(f)
                except:
                    return []

            if items:
                self.start_page = max(item["page"] for item in items) + 1

            return items

        return []
        # -------------------------
    def convert(self):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.images_scale = 2.0
        pipeline_options.generate_page_images = True
        pipeline_options.generate_picture_images = True

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            }
        )

    # -------------------------
    def pdf_size(self):
        pdf = fitz.open(self.document_path)
        return len(pdf)

    # -------------------------
    def extract_text(self):

        n = self.pdf_size()
        converter = self.convert()

        for page_no in range(self.start_page, n + 1):

            doc = converter.convert(
                self.document_path,
                page_range=(page_no, page_no)
            ).document

            for item, level in doc.iterate_items():

                if isinstance(item, SectionHeaderItem):
                    self.items.append({
                        "type": "header",
                        "text": item.text,
                        "page": page_no
                    })

                elif isinstance(item, TextItem):
                    self.items.append({
                        "type": "text",
                        "text": item.text,
                        "page": page_no
                    })

                elif isinstance(item, TableItem):
                    self.items.append({
                        "type": "table",
                        "text": item.export_to_markdown(doc),
                        "page": page_no
                    })

                elif item.label.value == "caption":
                    self.items.append({
                        "type": "caption",
                        "text": item.text,
                        "page": page_no
                    })

            print(f"Page {page_no} processed")

            with open(self.target_path, "w", encoding="utf-8") as f:
                json.dump(self.items, f, indent=2, ensure_ascii=False)