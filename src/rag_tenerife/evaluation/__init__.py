"""Evaluación de la recuperación, la fidelidad y los parámetros.

Los gráficos se generan en ``rag_tenerife.evaluation.plots``. Solo ese módulo
requiere Matplotlib, incluido en el grupo de dependencias ``eval``.
"""

from rag_tenerife.evaluation.dataset import (
    EvaluationDataset,
    EvaluationError,
    load_dataset,
    relevant_groups,
)
from rag_tenerife.evaluation.experiments import (
    chunking_table,
    intact_question_ids,
    paired_table,
    run_chunking_experiment,
    run_temperature_experiment,
    split_quote_table,
    temperature_table,
    unsupported_table,
    variation_table,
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
