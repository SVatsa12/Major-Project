Statutory non-compliance and regulatory deficits in the public
documentation of consumer platforms operating in India. The
framework rests on three components. First, a canonical taxonomy of
38 assessable rules, distilled from the three governing instruments
and organized into 14 regulatory categories, with each rule paired
with a checkable test. Second, a single-stage, context-conditioned
classifier assigns each clause one of three verdicts: Compliant,
Partially Compliant, or Not Addressed. It combines all-MiniLM-L6-v2
sentence embeddings with an eight-dimensional actionability feature
space, which measures hedging frequency, action verbs, contact
mechanisms, and commitment markers, and scores them through a
balanced, L2-regularized logistic regression head. Third, a strict
weighted scoring scheme gives a rule full credit only when at least
one clause is fully compliant, and half credit when only partial
clauses exist. It then aggregates clause verdicts into platform
scorecards covering breadth, quality, and effective compliance.

We evaluate the framework on an annotated corpus of 826 clauses from
six canonical platforms: WhatsApp, Meta, Telegram, Snapchat, Google,
and YouTube. The corpus contains 268 WhatsApp clauses (78 governance
clauses), 149 Meta clauses (39 governance clauses), 131 Telegram clauses
(29 governance clauses), 112 Snapchat clauses (28 governance clauses),
106 Google clauses (44 governance clauses), and 60 YouTube clauses
(22 governance clauses), totaling 240 governance clauses. Under
stratified five-fold cross-validation, the
classifier reaches 88.26% accuracy and a macro-F1 of 0.7712. It
isolates statutory omissions, the Not Addressed class, with an F1
of 0.9614. The audit reveals wide divergence between platforms.
WhatsApp records the highest combined statutory score at 48.7%, and
YouTube the lowest at 17.1%. Obligations on Data Principal Rights
and Security Safeguards are addressed most consistently, while breach
notification, automated decision-making, sensitive data handling,
and Significant Data Fiduciary obligations remain largely
unaddressed.

Our contributions are four: a reproducible downselection of nine
Indian frameworks to three governing instruments, along with a
38-rule assessable taxonomy derived from them; an actionability-aware
classification approach that treats omission and hedging as explicit
signals of non-compliance; a strict weighted scoring framework that
separates breadth of coverage from depth of commitment; and an
empirical audit of six major platforms that identifies the regulatory
categories where Indian statutory requirements are most often unmet.
