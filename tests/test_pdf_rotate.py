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


def rotate(payload, pages="2", rotation=90, filename="source.pdf"):
    return client.post(
        "/api/pdf/rotate",
        data={"pages": pages, "rotation": str(rotation)},
        files={"file": (filename, io.BytesIO(payload), "application/pdf")},
    )


@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_rotate_changes_only_selected_page_and_preserves_content(degrees):
    response = rotate(make_pdf("first", "second", "third"), pages="2", rotation=degrees)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.headers["x-output-filename"] == "rotated.pdf"
    assert response.headers["x-output-size"] == str(len(response.content))
    assert response.headers["cache-control"] == "no-store"

    document = fitz.open(stream=response.content, filetype="pdf")
    try:
        assert document.page_count == 3
        assert [page.rotation for page in document] == [0, degrees, 0]
        assert ["first" in page.get_text() for page in document] == [True, False, False]
        assert "second" in document[1].get_text()
        assert "third" in document[2].get_text()
    finally:
        document.close()


def test_rotate_selected_pages_in_range():
    response = rotate(make_pdf("one", "two", "three"), pages="1,3", rotation=270)

    assert response.status_code == 200
    document = fitz.open(stream=response.content, filetype="pdf")
    try:
        assert [page.rotation for page in document] == [270, 0, 270]
    finally:
        document.close()


@pytest.mark.parametrize("selection", ["", "0", "4", "3-1", "1,,2", "1,1"])
def test_rotate_rejects_invalid_page_selections(selection):
    response = rotate(make_pdf("one", "two", "three"), pages=selection)
    assert response.status_code == 422


@pytest.mark.parametrize("degrees", [0, 45, 360, -90])
def test_rotate_rejects_unsupported_angles(degrees):
    response = rotate(make_pdf("one"), pages="1", rotation=degrees)
    assert response.status_code == 400


def test_rotate_rejects_non_pdf_extension():
    response = rotate(make_pdf("one"), filename="notes.txt")
    assert response.status_code == 415


def test_rotate_rejects_corrupt_pdf():
    response = rotate(b"not a PDF")
    assert response.status_code == 422


def test_rotate_rejects_password_protected_pdf():
    response = rotate(make_pdf("secret", password="test-password"))
    assert response.status_code == 422


def test_rotate_enforces_upload_limit(monkeypatch):
    monkeypatch.setattr(service, "MAX_BUFFERED_UPLOAD_BYTES", 10)
    monkeypatch.setattr(service, "MAX_BUFFERED_UPLOAD_MB", 1)

    response = rotate(make_pdf("page"))
    assert response.status_code == 413


def test_rotate_helper_rejects_boolean_angle():
    with pytest.raises(ValueError, match="Rotation must be"):
        service.rotate_pdf_pages(make_pdf("one"), "1", True)
