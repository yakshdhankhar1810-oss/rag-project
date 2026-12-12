from rag import load_pdf, chunk_pages

pages = load_pdf("data/sample.pdf")
print("Text wale pages:", len(pages))

chunks = chunk_pages(pages)
print("Total chunks:", len(chunks))

print("\nPehla chunk:")
print(chunks[0])
