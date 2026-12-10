from agent.schemas import ResearchTask


def build_queries(task: ResearchTask) -> list[str]:
    """整理 Planner 给出的查询词：去空白、去重，最多保留 3 条。"""
    queries = []

    for query in task.queries:
        query = query.strip()

        if query and query not in queries:
            queries.append(query)

    if not queries:
        raise ValueError("当前研究任务没有可用的检索词")

    return queries[:3]