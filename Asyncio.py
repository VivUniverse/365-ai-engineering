import asyncio


report = []


async def process_job(job, semaphore, lock):
    async with semaphore:
        print(f"🤖 Agent processing: {job}...")
        await asyncio.sleep(0.5)
        async with lock:
            report.append(job)
            return f"{job} complete"
        

async def worker(name, queue, semaphore, lock, event):
    await event.wait()

    while True:
        jobs = await queue.get()

        if jobs is None:
            queue.task_done()
            break

        else:

            await process_job(jobs, semaphore, lock)
            queue.task_done()


async def boot(event):
    print("🚀 System booting...")
    await asyncio.sleep(1)
    event.set()
    print("✅ System live!")


async def main():
    queue = asyncio.Queue()
    semaphore = asyncio.Semaphore(2)
    lock = asyncio.Lock()
    event = asyncio.Event()

    await queue.put("job_A")
    await queue.put("job_B")
    await queue.put("job_C")
    await queue.put("job_D")
    await queue.put("job_E")
    await queue.put("job_F")
    await queue.put(None)
    await queue.put(None)

    task1 = asyncio.create_task(boot(event))

    await asyncio.gather(worker("Nova", queue, semaphore, lock, event),
                         worker("Hana", queue, semaphore, lock, event))

    print(f"📋 Final report: {report}")


if __name__ == "__main__":
    asyncio.run(main())