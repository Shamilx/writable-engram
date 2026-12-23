# Exp 6: Dynamic In-Place Overwriting & Instant Delete (`Qwen/Qwen2.5-3B`)

- **Model:** `Qwen/Qwen2.5-3B` (`float16`, Colab T4 GPU, `float32` master RAM table)
- **Hook Layer:** `12/36` | **Avg Overwrite Time:** `12.29s/fact` | **Instant Delete Time:** `0.0861 ms` | **Collision:** `0.00%`

| Metric | Score |
| :--- | :---: |
| Overwritten Direct ($A \to B_2$) | 3/3 (100.0%) |
| Overwritten Zero-Shot Multi-Hop ($A \to C_2$) | 3/3 (100.0%) |
| Stale $C_1$ Bleed | 0/3 (0.0%) |
| Same-Entity Untouched Attribute (`language`) | 3/3 (100.0%) |
| Untouched Entities (`Tralon`, `Mirek`) | 2/2 (100.0%) |
| Old World Knowledge Retention ($B \to C$) | 5/5 (100.0%) |
| Instant $O(1)$ Delete (`Tralon::country`, `0.0861 ms`) | Erased (`True`), `language` intact (`True`) |
