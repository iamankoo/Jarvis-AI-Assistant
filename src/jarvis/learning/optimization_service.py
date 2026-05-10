import asyncio
import logging

from jarvis.learning.self_improvement_engine import SelfImprovementEngine
from jarvis.memory.memory_service import MemoryService

logger = logging.getLogger(__name__)


class OptimizationService:
    def __init__(self, memory_service: MemoryService, self_improvement: SelfImprovementEngine) -> None:
        self.memory_service = memory_service
        self.self_improvement = self_improvement
        self._task: asyncio.Task | None = None

    def start_background_jobs(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run_periodic_maintenance())

    def stop_background_jobs(self) -> None:
        if self._task:
            self._task.cancel()
            self._task = None

    async def _run_periodic_maintenance(self) -> None:
        """
        Runs maintenance tasks periodically (e.g. daily, but set to hourly for testing).
        """
        while True:
            try:
                # In production, this would sleep for 24 hours. 
                # For testing, we'll sleep for 1 hour.
                await asyncio.sleep(3600)
                await self.run_maintenance_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in maintenance cycle: {e}")
                await asyncio.sleep(300) # Retry after 5 mins

    async def run_maintenance_cycle(self) -> None:
        logger.info("Starting memory maintenance cycle...")
        
        # 1. Decay old memories
        # We can implement a job that physically deletes memories below a certain threshold
        # For now, hybrid ranker naturally decays them, but we could delete them here.
        
        # 2. Run self-improvement analysis
        suggestions = await self.self_improvement.analyze_recent_failures()
        if suggestions:
            logger.info(f"Generated {len(suggestions)} optimization suggestions.")
            for sug in suggestions:
                logger.info(f"Suggestion: {sug['issue']} -> {sug['recommendation']}")
                
                # We could auto-inject these into procedural memory
                await self.memory_service.remember(
                    content=f"Self-Optimization Rule: {sug['recommendation']}",
                    category="system_rule",
                    importance_score=0.9
                )
        
        logger.info("Maintenance cycle complete.")
