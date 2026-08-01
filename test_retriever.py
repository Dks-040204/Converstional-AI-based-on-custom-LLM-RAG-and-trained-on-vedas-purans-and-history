import os
import shutil
import unittest
from scripture_retriever import ScriptureRetriever

TEST_CORPUS_DIR = "test_corpus_tmp"
TEST_INDEX_PATH = "test_faiss_index.idx"
TEST_METADATA_PATH = "test_data.pkl"

class TestScriptureRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create temporary corpus directory
        os.makedirs(TEST_CORPUS_DIR, exist_ok=True)
        
        # Sample Passage 1: Bhagavad Gita
        with open(os.path.join(TEST_CORPUS_DIR, "BhagavadGita_Sample.txt"), "w", encoding="utf-8") as f:
            f.write(
                "--- Page 1 ---\n"
                "Verse 2.47: You have a right to perform your prescribed duties, but you are not entitled to the fruits of your actions. Never consider yourself the cause of the results of your activities, nor be attached to inaction.\n"
                "Verse 2.48: Be steadfast in yoga, O Arjuna. Perform your duty an abandonment of all attachment to success or failure."
            )

        # Sample Passage 2: Rig Veda
        with open(os.path.join(TEST_CORPUS_DIR, "RigVeda_Sample.txt"), "w", encoding="utf-8") as f:
            f.write(
                "[Page 12]\n"
                "1.1.1 I glorify Agni, the high priest of the sacrifice, the divine minister, the offerer of oblations, best giver of treasure.\n"
                "1.1.2 May Agni, praised by ancient and modern seers, conduct the gods hither."
            )

        # Sample Passage 3: Upanishad
        with open(os.path.join(TEST_CORPUS_DIR, "IshaUpanishad_Sample.txt"), "w", encoding="utf-8") as f:
            f.write(
                "--- Page 1 ---\n"
                "Verse 1: All this, whatever moves in this moving world, is enveloped by God. Therefore, find enjoyment by renouncing attachment; do not covet anyone else's wealth."
            )

    @classmethod
    def tearDownClass(cls):
        # Clean up temporary test files
        if os.path.exists(TEST_CORPUS_DIR):
            shutil.rmtree(TEST_CORPUS_DIR)
        if os.path.exists(TEST_INDEX_PATH):
            os.remove(TEST_INDEX_PATH)
        if os.path.exists(TEST_METADATA_PATH):
            os.remove(TEST_METADATA_PATH)

    def test_indexing_and_retrieval(self):
        retriever = ScriptureRetriever(
            corpus_dir=TEST_CORPUS_DIR,
            index_path=TEST_INDEX_PATH,
            metadata_path=TEST_METADATA_PATH
        )
        total_indexed = retriever.build_index(force_rebuild=True)
        self.assertGreater(total_indexed, 0, "Retriever should index at least 1 passage.")

        # Test Query 1: Duty and fruits of action
        results_gita = retriever.retrieve("prescribed duties fruits of actions", top_k=2)
        self.assertGreater(len(results_gita), 0, "Query should yield results.")
        top_source = results_gita[0]["source"]
        self.assertEqual(top_source, "BhagavadGita_Sample.txt", "Top source for duty query should be Bhagavad Gita.")
        self.assertIn("Verse 2.47", results_gita[0].get("verse", ""), "Verse reference should be captured.")

        # Test Query 2: Agni high priest
        results_agni = retriever.retrieve("Who is Agni the high priest of sacrifice?", top_k=2)
        self.assertGreater(len(results_agni), 0, "Query should yield results.")
        self.assertEqual(results_agni[0]["source"], "RigVeda_Sample.txt", "Top source for Agni query should be Rig Veda.")

        print("\n[TestScriptureRetriever PASSED] All sample indexing and retrieval assertions verified successfully!")

if __name__ == "__main__":
    unittest.main()
