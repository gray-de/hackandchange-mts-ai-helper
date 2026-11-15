from fastapi import Request

from app.runtime import Runtime


def get_runtime(request: Request) -> Runtime:
    return request.app.state.rt
