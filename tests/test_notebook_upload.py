import os
import unittest

from notebook_upload import load_uploaded_notebook


class UploadedNotebookTests(unittest.TestCase):
    def test_each_upload_uses_a_unique_path_and_cleans_it_up(self):
        observed_paths = []

        class Uploaded:
            def __init__(self, value):
                self.value = value

            def getvalue(self):
                return self.value

        class Loader:
            def __init__(self, path, **kwargs):
                observed_paths.append(path)
                self.path = path

            def load(self):
                with open(self.path, "rb") as notebook:
                    return [type("Document", (), {"page_content": notebook.read().decode()})()]

        self.assertEqual(load_uploaded_notebook(Uploaded(b"first"), Loader), "first")
        self.assertEqual(load_uploaded_notebook(Uploaded(b"second"), Loader), "second")
        self.assertEqual(len(observed_paths), 2)
        self.assertNotEqual(observed_paths[0], observed_paths[1])
        self.assertTrue(all(not os.path.exists(path) for path in observed_paths))

    def test_temporary_file_is_removed_when_loader_fails(self):
        class Uploaded:
            def getvalue(self):
                return b"invalid notebook"

        observed_paths = []

        class FailingLoader:
            def __init__(self, path, **kwargs):
                observed_paths.append(path)

            def load(self):
                raise RuntimeError("parse failed")

        with self.assertRaisesRegex(RuntimeError, "parse failed"):
            load_uploaded_notebook(Uploaded(), FailingLoader)
        self.assertEqual(len(observed_paths), 1)
        self.assertFalse(os.path.exists(observed_paths[0]))

    def test_empty_document_result_is_rejected_and_cleaned(self):
        class Uploaded:
            def getvalue(self):
                return b"{}"

        observed_paths = []

        class EmptyLoader:
            def __init__(self, path, **kwargs):
                observed_paths.append(path)

            def load(self):
                return []

        with self.assertRaisesRegex(ValueError, "readable documents"):
            load_uploaded_notebook(Uploaded(), EmptyLoader)
        self.assertFalse(os.path.exists(observed_paths[0]))


if __name__ == "__main__":
    unittest.main()
