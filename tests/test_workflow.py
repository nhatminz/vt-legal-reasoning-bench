import asyncio

from shared.evaluation.workflow import pipelined_samples


def test_stream_bounds_waiting_results_and_skips_failed_generation():
    async def execute():
        generated = []
        judged = []
        saturated = asyncio.Event()
        resume_judge = asyncio.Event()

        async def generate(sample):
            generated.append(sample)
            # One active Judge, one queued result and two Generator workers
            # holding results while the queue is full.
            if len(generated) == 4:
                saturated.set()
            return sample != 5

        async def judge(sample):
            judged.append(sample)
            await resume_judge.wait()

        async def check_capacity():
            await saturated.wait()
            assert len(generated) == 4 and len(judged) == 1
            resume_judge.set()

        await asyncio.wait_for(asyncio.gather(
            pipelined_samples(list(range(7)), [], generator_concurrency=2, judge_concurrency=1,
                              queue_size=1, generate=generate, judge=judge),
            check_capacity(),
        ), timeout=3)
        assert sorted(judged) == [0, 1, 2, 3, 4, 6]

    asyncio.run(execute())
