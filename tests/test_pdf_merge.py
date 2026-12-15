import io

import fitz
import pytest
from fastapi.testclient import TestClient

import app as service


client = TestClient(service.app)


def make_pdf(*labels, password=None):
    document = fitz.open()
    for label in labels:
        page = document.new_page()
        page.insert_text((72, 72), label)
    output = document.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256 if password else fitz.PDF_ENCRYPT_NONE,
        owner_pw=password or "",
        user_pw=password or "",
    )
    document.close()
    return output


def upload(files):
    return client.post(
        "/api/pdf/merge",
        files=[
            ("files", (name, io.BytesIO(payload), "application/pdf"))
            for name, payload in files
        ],
    )


def test_merge_returns_valid_pdf_with_pages_in_upload_order():
    response = upload([
        ("first.pdf", make_pdf("first page")),
        ("second.pdf", make_pdf("second page", "third page")),
    ])

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.headers["x-output-filename"] == "merged.pdf"
    assert response.headers["x-output-size"] == str(len(response.content))
    assert response.headers["cache-control"] == "no-store"

    merged = fitz.open(stream=response.content, filetype="pdf")
    try:
        assert merged.page_count == 3
        text = [page.get_text() for page in merged]
        assert "first page" in text[0]
        assert "second page" in text[1]
        assert "third page" in text[2]
    finally:
        merged.close()


def test_merge_requires_at_least_two_files():
    response = upload([("only.pdf", make_pdf("one"))])

    assert response.status_code == 400
    assert response.json()["detail"] == "Upload at least two PDF files to merge."


def test_merge_rejects_non_pdf_extension():
    response = upload([
        ("first.pdf", make_pdf("one")),
        ("notes.txt", b"not a PDF"),
    ])

    assert response.status_code == 415
    assert "not a PDF file" in response.json()["detail"]


def test_merge_rejects_corrupt_pdf():
    response = upload([
        ("first.pdf", make_pdf("one")),
        ("broken.pdf", b"this is not a PDF"),
    ])

    assert response.status_code == 422
    assert "valid PDF" in response.json()["detail"]


def test_merge_rejects_password_protected_pdf():
    response = upload([
        ("first.pdf", make_pdf("one")),
        ("locked.pdf", make_pdf("secret", password="test-password")),
    ])

    assert response.status_code == 422
    assert "password-protected" in response.json()["detail"]


def test_merge_enforces_combined_upload_limit(monkeypatch):
    monkeypatch.setattr(service, "MAX_BUFFERED_UPLOAD_BYTES", 20)
    monkeypatch.setattr(service, "MAX_BUFFERED_UPLOAD_MB", 1)

    response = upload([
        ("first.pdf", make_pdf("first page")),
        ("second.pdf", make_pdf("second page")),
    ])

    assert response.status_code == 413
    assert "Combined PDF uploads exceed" in response.json()["detail"]


def test_merge_rejects_more_than_twenty_files():
    files = [(f"{index}.pdf", make_pdf(str(index))) for index in range(21)]

    response = upload(files)

    assert response.status_code == 400
    assert "maximum of 20" in response.json()["detail"]


def test_merge_helper_rejects_single_document():
    with pytest.raises(ValueError, match="at least two"):
        service.merge_pdf_documents([make_pdf("only one")])



def test_merge_preserves_internal_links_and_annotations():
    source = fitz.open()
    source.new_page()
    source.new_page()
    # Adding pages invalidates previously returned Page handles in PyMuPDF.
    # Reacquire pages from the document before creating links and annotations.
    source[0].insert_link({
        "kind": fitz.LINK_GOTO,
        "from": fitz.Rect(50, 50, 150, 90),
        "page": 1,
        "to": fitz.Point(72, 72),
    })
    annotation = source[1].add_text_annot((72, 100), "review note")
    annotation.update()
    payload = source.tobytes()
    source.close()

    merged_bytes = service.merge_pdf_documents([payload, make_pdf("final page")])
    merged = fitz.open(stream=merged_bytes, filetype="pdf")
    try:
        assert merged.page_count == 3
        links = merged[0].get_links()
        assert len(links) == 1
        assert links[0]["page"] == 1
        annotations = list(merged[1].annots() or [])
        assert len(annotations) == 1
        assert annotations[0].info["content"] == "review note"
    finally:
        merged.close()



def extract(payload, pages, filename="source.pdf"):
    return client.post(
        "/api/pdf/extract",
        data={"pages": pages},
        files={"file": (filename, io.BytesIO(payload), "application/pdf")},
    )


def test_extract_returns_requested_pages_in_requested_order():
    response = extract(make_pdf("first", "second", "third"), "3,1-2")

    assert response.status_code == 200
    assert response.headers["x-output-filename"] == "extracted.pdf"
    assert response.headers["cache-control"] == "no-store"
    document = fitz.open(stream=response.content, filetype="pdf")
    try:
        assert document.page_count == 3
        assert ["first" in document[i].get_text() for i in range(3)] == [False, True, False]
        assert "third" in document[0].get_text()
        assert "first" in document[1].get_text()
        assert "second" in document[2].get_text()
    finally:
        document.close()


@pytest.mark.parametrize("selection", ["", "0", "4", "3-1", "1,,2", "one", "1,1"])
def test_extract_rejects_invalid_page_selections(selection):
    response = extract(make_pdf("first", "second", "third"), selection)
    assert response.status_code == 422


def test_extract_rejects_non_pdf_extension():
    response = extract(make_pdf("one"), "1", filename="notes.txt")
    assert response.status_code == 415


def test_extract_rejects_corrupt_pdf():
    response = extract(b"not a PDF", "1")
    assert response.status_code == 422


def test_extract_rejects_password_protected_pdf():
    response = extract(make_pdf("secret", password="test-password"), "1")
    assert response.status_code == 422


def test_extract_enforces_upload_limit(monkeypatch):
    monkeypatch.setattr(service, "MAX_BUFFERED_UPLOAD_BYTES", 10)
    monkeypatch.setattr(service, "MAX_BUFFERED_UPLOAD_MB", 1)
    response = extract(make_pdf("page"), "1")
    assert response.status_code == 413


def test_extract_helper_rejects_duplicate_and_out_of_range_pages():
    with pytest.raises(ValueError, match="more than once"):
        service.parse_pdf_page_ranges("1,1", 2)
    with pytest.raises(ValueError, match="between 1 and 2"):
        service.parse_pdf_page_ranges("3", 2)
