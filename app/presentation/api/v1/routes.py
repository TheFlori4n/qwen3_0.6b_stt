from fastapi import APIRouter, Depends

from app.presentation.api.v1.endpoints.route_transcriptions import router as transcriptions_router
from app.presentation.api.security import require_api_key

# router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])
router = APIRouter(prefix="/v1")
router.include_router(transcriptions_router)
