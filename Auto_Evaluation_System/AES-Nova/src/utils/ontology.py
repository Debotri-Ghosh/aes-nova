"""WRITING_ONTOLOGY: shared vocabulary of writing-quality concepts used to
drive rubric adaptation and feedback templates."""

WRITING_ONTOLOGY = {
    "lexical": {
        "concepts": ["vocabulary", "word_choice", "terminology", "synonyms", "precision"],
        "indicators": [
            "uses varied vocabulary",
            "precise word choice",
            "avoids repetition",
            "uses domain-specific terminology appropriately",
        ],
    },
    "coherence": {
        "concepts": ["logical_flow", "transitions", "cohesion", "referential_clarity"],
        "indicators": [
            "ideas flow smoothly",
            "clear transitions between ideas",
            "pronoun references are unambiguous",
        ],
    },
    "argumentation": {
        "concepts": ["claim", "evidence", "rebuttal", "warrant", "counterargument"],
        "indicators": [
            "supports claims with evidence",
            "addresses counterarguments",
            "draws clear conclusions from evidence",
        ],
    },
    "discourse": {
        "concepts": ["paragraph_structure", "topic_sentences", "conclusion", "introduction"],
        "indicators": [
            "clear paragraph organization",
            "each paragraph has a topic sentence",
            "essay has a clear introduction and conclusion",
        ],
    },
    "sentence": {
        "concepts": ["syntax", "sentence_variety", "complexity", "readability"],
        "indicators": [
            "varies sentence length and structure",
            "avoids run-on or fragment sentences",
            "appropriate readability for audience",
        ],
    },
    "grammar": {
        "concepts": ["grammar", "spelling", "punctuation", "mechanics"],
        "indicators": [
            "few grammatical errors",
            "correct punctuation usage",
            "correct spelling throughout",
        ],
    },
    "creative": {
        "concepts": ["voice", "imagery", "tone", "originality"],
        "indicators": [
            "distinctive authorial voice",
            "uses vivid imagery",
            "maintains consistent tone",
        ],
    },
    "academic": {
        "concepts": ["citation", "thesis", "analysis", "objectivity"],
        "indicators": [
            "clear thesis statement",
            "supports analysis with sources",
            "maintains objective academic tone",
        ],
    },
}

RUBRIC_PRESETS = {
    "general": {
        "weights": {"lexical": 0.2, "sentence": 0.2, "discourse": 0.2, "argumentation": 0.2, "grammar": 0.2},
        "focus": ["coherence", "lexical", "grammar"],
    },
    "academic": {
        "weights": {"lexical": 0.15, "sentence": 0.15, "discourse": 0.2, "argumentation": 0.3, "grammar": 0.2},
        "focus": ["academic", "argumentation", "coherence"],
    },
    "creative": {
        "weights": {"lexical": 0.3, "sentence": 0.25, "discourse": 0.15, "argumentation": 0.1, "grammar": 0.2},
        "focus": ["creative", "lexical", "sentence"],
    },
}
