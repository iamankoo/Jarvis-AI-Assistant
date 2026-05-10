class MemoryCompressor:
    def __init__(self, max_tokens: int = 2000) -> None:
        self.max_tokens = max_tokens

    def compress_context(self, context_strings: list[str]) -> list[str]:
        """
        Compresses a list of memory strings to fit within token limits.
        For now, uses a rough character-to-token heuristic.
        """
        compressed = []
        current_length = 0
        
        # Heuristic: 1 token ~= 4 chars
        max_chars = self.max_tokens * 4
        
        for item in context_strings:
            item_len = len(item)
            if current_length + item_len > max_chars:
                # Truncate the last item if it doesn't fit entirely
                remaining = max_chars - current_length
                if remaining > 50:
                    compressed.append(item[:remaining] + "... [truncated]")
                break
                
            compressed.append(item)
            current_length += item_len
            
        return compressed
