LABEL_LIST = ["O", "B-CREDIT_CARD", "I-CREDIT_CARD", "B-PHONE", "I-PHONE", "B-EMAIL", "I-EMAIL", "B-PERSON_NAME", "I-PERSON_NAME", "B-CITY", "I-CITY"]
label2id = {l:i for i,l in enumerate(LABEL_LIST)}
id2label = {i:l for i,l in enumerate(LABEL_LIST)}
