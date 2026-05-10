from __future__ import annotations


class ScreenAwarenessEngine:
    def describe(self, screen_text: str | None = None) -> str:
        if screen_text:
            preview = screen_text.strip().replace("\n", " ")
            return f"Screen context available: {preview[:180]}"
        return "No live screen OCR was attached to this request."

    def capabilities(self) -> list[str]:
        return [
            "OCR-ready screen analysis",
            "Multimodal screen reasoning integration point",
            "Future webcam and gesture adapter surface",
        ]
