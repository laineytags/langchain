"""Backward compatibility imports for langchain-text-splitters."""
import warnings

from langchain_core.text_splitters import (
    CharacterTextSplitter,
    ElementType,
    ExperimentalMarkdownSyntaxTextSplitter,
    HTMLHeaderTextSplitter,
    HTMLSectionSplitter,
    HTMLSemanticPreservingSplitter,
    HeaderType,
    JSFrameworkTextSplitter,
    KonlpyTextSplitter,
    Language,
    LatexTextSplitter,
    LineType,
    MarkdownHeaderTextSplitter,
    MarkdownTextSplitter,
    NLTKTextSplitter,
    PythonCodeTextSplitter,
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
    SentenceTransformersTokenTextSplitter,
    SpacyTextSplitter,
    TextSplitter,
    TokenTextSplitter,
    Tokenizer,
    split_text_on_tokens,
)

warnings.warn(
    "langchain-text-splitters is deprecated. "
    "Text splitters are now available in langchain-core. "
    "Please import from langchain_core.text_splitters instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "CharacterTextSplitter",
    "ElementType",
    "ExperimentalMarkdownSyntaxTextSplitter",
    "HTMLHeaderTextSplitter",
    "HTMLSectionSplitter",
    "HTMLSemanticPreservingSplitter",
    "HeaderType",
    "JSFrameworkTextSplitter",
    "KonlpyTextSplitter",
    "Language",
    "LatexTextSplitter",
    "LineType",
    "MarkdownHeaderTextSplitter",
    "MarkdownTextSplitter",
    "NLTKTextSplitter",
    "PythonCodeTextSplitter",
    "RecursiveCharacterTextSplitter",
    "RecursiveJsonSplitter",
    "SentenceTransformersTokenTextSplitter",
    "SpacyTextSplitter",
    "TextSplitter",
    "TokenTextSplitter",
    "Tokenizer",
    "split_text_on_tokens",
]
