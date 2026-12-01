from pypdf import PdfReader
def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    extracted_text = ""
    for page_number, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            extracted_text += text + "\n"
    return extracted_text

# Test the function
if __name__ == "__main__":

    pdf_path = "documents/inventory_report.pdf"

    text = extract_text(pdf_path)

    print("PDF text extracted successfully!")
    print("\nExtracted content:\n")
    print(text[:2000])


def split_into_chunks(text, chunk_size=800, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    pdf_path = "documents/inventory_report.pdf"

    text = extract_text(pdf_path)

    chunks = split_into_chunks(text)

    print("PDF extracted successfully!")
    print("Total characters:", len(text))
    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i+1} ---")
        print(chunk)
