from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.models import User
from backend.repositories import user_preference as repo
from backend.router.auth import get_current_user
from backend.schemas.user_preference import (
    PreferenceKey,
    PreferenceWrite,
    PreferenceResponse,
)


router = APIRouter(
    prefix="/api/preferences",
    tags=["长期记忆管理"],
)


@router.get("", response_model=list[PreferenceResponse])
def list_preferences(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """获取当前用户的全部长期记忆"""

    return repo.list_preferences(db, current_user.id)


@router.get("/{key}", response_model=PreferenceResponse)
def get_preference(
    key: PreferenceKey,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """获取指定类型的长期记忆"""

    preference = repo.get_preference(
        db,
        current_user.id,
        key,
    )

    if preference is None:
        raise HTTPException(
            status_code=404,
            detail="该记忆不存在",
        )

    return preference


@router.put("/{key}", response_model=PreferenceResponse)
def save_preference(
    key: PreferenceKey,
    data: PreferenceWrite,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """新增或更新长期记忆"""

    preference = repo.upsert_preference(
        db,
        current_user.id,
        key,
        data.value,
    )

    db.commit()

    return preference


@router.delete("/{key}", status_code=204)
def delete_preference(
    key: PreferenceKey,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """删除指定长期记忆"""

    if not repo.delete_preference(db, current_user.id, key):
        raise HTTPException(
            status_code=404,
            detail="该记忆不存在",
        )

    db.commit()