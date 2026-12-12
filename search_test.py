from rag import load_pdf, chunk_pages, build_index, search

pages = load_pdf("data/sample.pdf")
chunks = chunk_pages(pages)
index = build_index(chunks)
print(f"\nIndex ready: {len(chunks)} chunks\n")

while True:
    query = input("Sawaal poocho (quit likho band karne ke liye): ")
    if query.strip().lower() == "quit":
        break
    results = search(query, index, chunks)
    for r in results:
        print(f"\n--- Page {r['page']} ---")
        print(r["text"][:400], "...")
    print()
