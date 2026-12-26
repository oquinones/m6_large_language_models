"""Evaluación de la recuperación y de la fidelidad de las respuestas.

Los gráficos están aparte, en ``rag_tenerife.evaluation.plots``, para que solo
ellos necesiten matplotlib (grupo de dependencias ``eval``).
"""

from rag_tenerife.evaluation.dataset import (
    EvaluationDataset,
    EvaluationError,
    load_dataset,
    relevant_groups,
)
from rag_tenerife.evaluation.faithfulness import (
    control_table,
    create_judge,
    evaluate_controls,
    evaluate_faithfulness,
    faithfulness_table,
)
from rag_tenerife.evaluation.ranking import (
    CATEGORY_LABELS,
    compare_modes,
    evaluate_retrieval,
    failure_table,
    results_table,
    summarize,
)
