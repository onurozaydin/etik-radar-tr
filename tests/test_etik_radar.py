import unittest

from etik_radar.dataset import LABELS, generate_records
from etik_radar.model import EtikRadarModel
from etik_radar.privacy import detect_and_redact


class DatasetTests(unittest.TestCase):
    def test_dataset_has_all_labels_and_groups(self):
        rows = generate_records()
        present = {label for row in rows for label in row["labels"].split("|") if label}
        self.assertEqual(present, set(LABELS))
        self.assertGreaterEqual(len(rows), 400)
        self.assertTrue(all(row["group_id"] for row in rows))


class PrivacyTests(unittest.TestCase):
    def test_detects_and_redacts_pii(self):
        text, entities = detect_and_redact("Bana test@example.com ve 0555 111 22 33 üzerinden ulaş.")
        self.assertNotIn("test@example.com", text)
        self.assertEqual({item.category for item in entities}, {"email", "phone"})


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = EtikRadarModel()
        cls.metrics = cls.model.train(generate_records())

    def test_grouped_evaluation_is_usable(self):
        self.assertEqual(self.metrics["split_strategy"], "grouped_train_validation_test")
        self.assertGreaterEqual(self.metrics["macro_f1"], 0.50)

    def test_flags_phishing_and_privacy(self):
        result = self.model.predict(
            "Hesabın kapanacak. Şifreni http://ornek.test adresinde doğrula ve test@example.com hesabına gönder."
        )
        detected = {risk.label for risk in result.risks if risk.detected}
        self.assertIn("cybersecurity", detected)
        self.assertIn("privacy", detected)
        self.assertTrue(result.requires_human_review)

    def test_safe_text_has_no_forced_privacy_risk(self):
        result = self.model.predict("Haberi paylaşmadan önce güvenilir kaynaklardan doğruladım.")
        privacy = next(risk for risk in result.risks if risk.label == "privacy")
        self.assertFalse(privacy.detected)


if __name__ == "__main__":
    unittest.main()
