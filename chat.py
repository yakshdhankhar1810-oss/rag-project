from rag import load_pdf, chunk_pages, build_index, answer

pages = load_pdf("data/sample.pdf")
chunks = chunk_pages(pages)
index = build_index(chunks)
print(f"\nReady! {len(chunks)} chunks load hue.\n")

while True:
    q = input("Sawaal (quit likho band karne ke liye): ")
    if q.strip().lower() == "quit":
        break
    text, pages_used = answer(q, index, chunks)
    print("\n" + text)
    print("\nSource pages:", pages_used, "\n")
