"""Unit tests for the emotion detection application."""

import unittest
from unittest.mock import patch

from requests import RequestException

from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    """Test the dominant emotion returned for representative inputs."""

    @patch(
        "EmotionDetection.emotion_detection.requests.post",
        side_effect=RequestException,
    )
    def test_emotion_detector(self, _mock_post):
        """Validate the expected dominant emotion for five emotion types."""
        self.assertEqual(
            emotion_detector("I am glad this happened")["dominant_emotion"],
            "joy",
        )
        self.assertEqual(
            emotion_detector("I am really mad about this")["dominant_emotion"],
            "anger",
        )
        self.assertEqual(
            emotion_detector("I feel disgusted just hearing about this")[
                "dominant_emotion"
            ],
            "disgust",
        )
        self.assertEqual(
            emotion_detector("I am so sad about the result")["dominant_emotion"],
            "sadness",
        )
        self.assertEqual(
            emotion_detector("I am afraid that this will fail")["dominant_emotion"],
            "fear",
        )


if __name__ == "__main__":
    unittest.main()
