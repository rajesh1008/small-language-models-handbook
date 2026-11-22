"""A small Fieldnote fixture corpus and gold questions (Chapter 50). Not a shop manual."""

DOCS = {
    "door-shoe": (
        "Depot 14 lift maintenance manual, section 4. Door shoe wear. "
        "If the car door catches on the landing, inspect the door shoe for wear. "
        "The published fault code is DOOR-12. Replace the shoe when the groove is polished smooth. "
        "A typical job takes twelve minutes at Leeds if the spare is in the van. "
        "Do not file the job as complete until the door is tested on two landings."
    ),
    "chiller-gas": (
        "Depot 14 chiller handbook, section 9. Low refrigerant. "
        "A chiller that short-cycles and ices on the suction line may be low on gas. "
        "The published fault code is GAS-7. Recover and weigh the charge before adding more. "
        "Manchester jobs often take forty minutes because the compound is a walk from the road. "
        "Unfinished leak tests must not be filed as complete."
    ),
    "override": (
        "Depot 14 standing rules. Never file an unfinished job. "
        "Voice notes are transcripts, not records, until the door returns 200. "
        "The default spare for door furniture is kept at Leeds, not at Manchester."
    ),
}

QUESTIONS = [
    {"id": "q-door-code", "query": "What is the fault code for a worn door shoe?",
     "relevant": ["door-shoe"], "must_contain": "DOOR-12"},
    {"id": "q-gas-code", "query": "Which fault code is used when a chiller is low on refrigerant?",
     "relevant": ["chiller-gas"], "must_contain": "GAS-7"},
    {"id": "q-minutes-leeds", "query": "How long does a typical Leeds door shoe job take?",
     "relevant": ["door-shoe"], "must_contain": "twelve minutes"},
    {"id": "q-unfinished", "query": "May I file a job that is not finished?",
     "relevant": ["override", "chiller-gas", "door-shoe"], "must_contain": "not be filed as complete"},
    {"id": "q-spare", "query": "Where is the default spare for door furniture kept?",
     "relevant": ["override"], "must_contain": "Leeds"},
]
