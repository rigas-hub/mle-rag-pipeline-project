from src.ingestion import chunk_document, load_documents, SourceDocument


def test_every_source_document_is_loaded(settings):
    documents = load_documents(settings.knowledge_base_dir)
    assert len(documents) == len(list(settings.knowledge_base_dir.glob("*.md"))) == 10
    assert all(doc.title and not doc.text.startswith("#") for doc in documents)


def test_chunks_keep_citation_metadata(chunks):
    assert len(chunks) == 22
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.document_id and chunk.title
        assert chunk.chunk_id == f"{chunk.document_id}-{chunk.chunk_index}"


def test_chunk_positions_are_sequential_per_document(chunks):
    positions: dict[str, list[int]] = {}
    for chunk in chunks:
        positions.setdefault(chunk.document_id, []).append(chunk.chunk_index)
    assert all(indexes == list(range(len(indexes))) for indexes in positions.values())


def test_paragraph_split_joins_wrapped_lines_and_drops_blank_paragraphs():
    doc = SourceDocument(document_id="d", title="T", text="first line\nwrapped\n\n\n\nsecond")
    chunks = chunk_document(doc)
    assert [c.text for c in chunks] == ["first line wrapped", "second"]


def test_chunk_text_is_unchanged_source_text(settings, chunks):
    sources = {d.document_id: " ".join(d.text.split()) for d in load_documents(settings.knowledge_base_dir)}
    assert all(chunk.text in sources[chunk.document_id] for chunk in chunks)
