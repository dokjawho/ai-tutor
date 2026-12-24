"""Extraction and chunking rules."""
from app import chunker, extract


def page(text, number=1):
    return {"page": number, "text": text}


def test_page_number_block_is_dropped_but_table_numbers_stay():
    assert extract.clean_block("SCIENCE\n136") == []
    assert extract.clean_block("Air\n346") == ["Air", "346"]


def test_overprinted_caption_is_collapsed():
    lines = ["Fig. 11.7:", "Fig. 11.7:", "Fig. 11.7: Low pitch"]
    assert extract.drop_repeats(lines) == ["Fig. 11.7: Low pitch"]


def test_no_split_after_fig():
    out = chunker.split_sentences([("It is shown in Fig. 11.2 here. Next one.", 1)])
    assert [s for s, _ in out] == ["It is shown in Fig. 11.2 here.", "Next one."]


def test_chunks_overlap_and_keep_pages():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(20))
    chunks = chunker.chunk_pages([page(text, 1), page(text, 2)], target_words=40, overlap_words=10)
    assert chunks[0]["text"].split(". ")[-1] in chunks[1]["text"]
    assert chunks[0]["pages"] == [1]
    assert chunks[-1]["pages"] == [2]


def test_very_long_sentence_is_cut():
    chunks = chunker.chunk_pages([page("word " * 500)], target_words=100, overlap_words=20)
    assert max(len(c["text"].split()) for c in chunks) <= 200
    assert sum(len(c["text"].split()) for c in chunks) >= 500


def test_wrapped_heading_and_exercises():
    text = "11.3.1 USES OF\nSOUND\n" + "Useful words here. " * 10 + "\nExercises\n" + "Why is it so? " * 10
    chunks = chunker.chunk_pages([page(text)])
    assert {c["section"] for c in chunks} == {"11.3.1 Uses of sound"}
