from insanely_fast_whisper.cli import resolve_attention


def test_default_is_sdpa():
    assert resolve_attention(False, "chunk") == ("sdpa", None)


def test_flash_with_chunk_timestamps_uses_flash():
    assert resolve_attention(True, "chunk") == ("flash_attention_2", None)


def test_flash_with_word_timestamps_falls_back_to_sdpa():
    implementation, warning = resolve_attention(True, "word")
    assert implementation == "sdpa"
    assert warning is not None


def test_no_flash_with_word_timestamps_stays_sdpa():
    assert resolve_attention(False, "word") == ("sdpa", None)
