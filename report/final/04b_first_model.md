## 4.5 First Model Implementation

*Experiments and text by: Anees Saheba Guddi*

The first model is RestoreKV \[4\] on Llama-3.1-8B-Instruct. We used the authors' released adapter for this model through kvpress and trained nothing. The reproduction covers the four compression ratios the comparison uses. On top of it we ran three extensions: quantization at equal memory, follow-up questions on the same document, and a context-length sweep on RULER.

{{INCLUDE members/anees/docs/ANEES_REPORT_CHAPTER.md 24 130 first_model}}
