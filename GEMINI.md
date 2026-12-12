# Strict Punctuation Rule: ASCII Hyphen ("-") Only

- **FORBIDDEN CHARACTERS:** Never use em-dash (`—`, U+2014) or en-dash (`–`, U+2013) under any circumstances.
- **ALLOWED CHARACTER:** Use EXCLUSIVELY the standard ASCII hyphen (`-`, U+002D) in ALL outputs: chat responses, explanations, markdown documentation, docstrings, code comments, commit messages, PR descriptions, and file edits.
- **USAGE:** Whenever you need a pause, parenthetical aside, separator, or numeric range, use `-` (e.g., ` - ` or `10-20`), never `—` or `–`.
- **PRE-OUTPUT CHECK:** Before finalizing any response or saving any file edit, scan your output and replace every occurrence of `—` or `–` with `-`.

Examples:
- Incorrect: `This is critical — especially in production.` / `Range: 10–20`
- Correct: `This is critical - especially in production.` / `Range: 10-20`
