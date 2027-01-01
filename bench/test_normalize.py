#!/usr/bin/env python3
from normalize import normalize_text, tokenize_words


def check(a, b, lang=""):
    na, nb = normalize_text(a, lang), normalize_text(b, lang)
    assert na == nb, (a, b, na, nb)


def main():
    check("Hello, World!", "hello world", "en")
    check("स्कीइंग मार्ग।", "स्कीइंग मार्ग", "hi")
    check("क्या हाल है?", "क्या हाल है", "hi")
    check("ड़", "ड", "hi")  # nukta fold
    check("آپ کیسے ہیں؟", "آپ کیسے ہیں", "ur")
    check("بندرٹی۔", "بندرٹی", "bn")
    assert tokenize_words("Ask not, what.", "en") == ["ask", "not", "what"]
    print("normalize tests passed")


if __name__ == "__main__":
    main()
