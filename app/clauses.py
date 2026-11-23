"""The 10 clause types, mapped to the exact CUAD v1 category labels.

`tests/test_clauses.py` checks the label spelling against the downloaded dataset when it is
present, and `evals/build_split.py` refuses to build splits if a label is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ValueKind = Literal["jurisdiction", "date", "duration", "none"]


@dataclass(frozen=True)
class ClauseType:
    key: str
    label: str  # exact CUAD category name
    question: str  # CUAD category description ("Details: ..." in the dataset)
    value_kind: ValueKind
    value_hint: str  # how the model should fill normalized_value
    query: str  # retrieval query (BM25 + embeddings)


CLAUSES: tuple[ClauseType, ...] = (
    ClauseType(
        key="governing_law",
        label="Governing Law",
        question="Which state/country's law governs the interpretation of the contract?",
        value_kind="jurisdiction",
        value_hint='The state or country whose law governs, e.g. "Delaware", "New York", '
        '"England", "Ontario, Canada". Not the courts or venue.',
        query="This Agreement shall be governed by and construed in accordance with the laws of "
        "the State of, without regard to conflict of laws principles. Governing law.",
    ),
    ClauseType(
        key="expiration_date",
        label="Expiration Date",
        question="On what date will the contract's initial term expire?",
        value_kind="date",
        value_hint="End of the initial term as YYYY-MM-DD when a date is stated or can be computed "
        'from a stated start date and length; "perpetual" if there is no fixed end; '
        'otherwise the length as stated, e.g. "5 years from the Effective Date".',
        query="The term of this Agreement shall commence on the Effective Date and continue for "
        "an initial term of years, expire on, unless earlier terminated. Term and expiration.",
    ),
    ClauseType(
        key="renewal_term",
        label="Renewal Term",
        question="What is the renewal term after the initial term expires? This includes "
        "automatic extensions and unilateral extensions with prior notice.",
        value_kind="duration",
        value_hint='Length of each renewal period, e.g. "1 year", "2 years", "6 months".',
        query="This Agreement shall automatically renew for successive renewal terms of one year "
        "unless either party gives notice of non-renewal. Renewal, extension of the term.",
    ),
    ClauseType(
        key="termination_for_convenience",
        label="Termination For Convenience",
        question="Can a party terminate this contract without cause (solely by giving a notice "
        "and allowing a waiting period to expire)?",
        value_kind="none",
        value_hint="null",
        query="Either party may terminate this Agreement for any reason or no reason, without "
        "cause, for convenience, upon days prior written notice to the other party.",
    ),
    ClauseType(
        key="cap_on_liability",
        label="Cap On Liability",
        question="Does the contract include a cap on liability upon the breach of a party's "
        "obligation? This includes time limitation for the counterparty to bring claims or "
        "maximum amount for recovery.",
        value_kind="none",
        value_hint="null",
        query="In no event shall either party's total aggregate liability exceed the amounts paid "
        "or payable under this Agreement. Limitation of liability, maximum liability cap.",
    ),
    ClauseType(
        key="uncapped_liability",
        label="Uncapped Liability",
        question="Is a party's liability uncapped upon the breach of its obligation in the "
        "contract? This also includes uncap liability for a particular type of breach such as IP "
        "infringement or breach of confidentiality obligation.",
        value_kind="none",
        value_hint="null",
        query="The limitation of liability shall not apply to breach of confidentiality, "
        "indemnification obligations, gross negligence or willful misconduct; exclusions from "
        "the liability cap, unlimited liability.",
    ),
    ClauseType(
        key="non_compete",
        label="Non-Compete",
        question="Is there a restriction on the ability of a party to compete with the "
        "counterparty or operate in a certain geography or business or technology sector?",
        value_kind="none",
        value_hint="null",
        query="Shall not, directly or indirectly, engage in or develop, market or sell any "
        "competing product or business that competes with the other party during the term. "
        "Non-competition covenant.",
    ),
    ClauseType(
        key="exclusivity",
        label="Exclusivity",
        question="Is there an exclusive dealing commitment with the counterparty? This includes "
        "a commitment to procure all “requirements” from one party of certain technology, goods, "
        "or services or a prohibition on licensing or selling technology, goods or services to "
        "third parties, or a prohibition on collaborating or working with other parties), "
        "whether during the contract or after the contract ends (or both).",
        value_kind="none",
        value_hint="null",
        query="Grants the exclusive right; shall be the sole and exclusive distributor; shall "
        "purchase all of its requirements exclusively from; shall not appoint any other "
        "distributor or sell to third parties in the territory. Exclusivity.",
    ),
    ClauseType(
        key="change_of_control",
        label="Change Of Control",
        question="Does one party have the right to terminate or is consent or notice required "
        "of the counterparty if such party undergoes a change of control, such as a merger, "
        "stock sale, transfer of all or substantially all of its assets or business, or "
        "assignment by operation of law?",
        value_kind="none",
        value_hint="null",
        query="In the event of a change of control, merger, acquisition, or sale of all or "
        "substantially all of the assets or voting stock of a party, the other party may "
        "terminate or consent is required.",
    ),
    ClauseType(
        key="anti_assignment",
        label="Anti-Assignment",
        question="Is consent or notice required of a party if the contract is assigned to a "
        "third party?",
        value_kind="none",
        value_hint="null",
        query="Neither party may assign or transfer this Agreement or any rights or obligations "
        "hereunder without the prior written consent of the other party. Assignment.",
    ),
)

CLAUSE_KEYS: tuple[str, ...] = tuple(c.key for c in CLAUSES)
CLAUSES_BY_KEY: dict[str, ClauseType] = {c.key: c for c in CLAUSES}
CLAUSES_BY_LABEL: dict[str, ClauseType] = {c.label: c for c in CLAUSES}

# Look-alikes that do NOT meet the CUAD definition. Used only by the verifier (approach C).
# Written from the CUAD definitions after the dev-set error analysis (evals/ERRORS.md).
NOT_THIS: dict[str, str] = {
    "governing_law": "A clause that only picks the courts, venue or arbitration seat.",
    "expiration_date": "Termination rights, notice periods or survival clauses.",
    "renewal_term": "A one-off extension that depends on a condition (for example a make-good "
    "period), or a term that continues only if both parties later agree in writing.",
    "termination_for_convenience": "Termination for breach, insolvency or other listed "
    "conditions or events; a notice of non-renewal at the end of the term.",
    "cap_on_liability": "A clause that says liability is unlimited or that a cap does not apply.",
    "uncapped_liability": "An indemnity, or a liability cap, on its own. This clause type needs "
    "text saying a cap or limitation does NOT apply to some claims, or that liability is "
    "unlimited.",
    "non_compete": "Confidentiality, non-solicitation of employees, or an exclusive appointment "
    "that does not restrict competing activity.",
    "exclusivity": "An ordinary supply or purchase obligation with no exclusive, sole, only or "
    '"all requirements" commitment; a contract or grant that is called non-exclusive.',
    "change_of_control": "An assignment clause that only lets a party assign WITHOUT consent in "
    "a merger or sale (no termination right and no consent or notice caused by the change "
    "of control).",
    "anti_assignment": "A clause that lets a party assign freely, with no consent or notice.",
}
