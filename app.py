import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
import uuid
import threading
import webbrowser
import sys
import asyncio
import signal
import atexit
from concurrent.futures import ThreadPoolExecutor

# ================= 配置 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "model_assets")
CHECKPOINT = os.path.join(ASSETS_DIR, "sharp_2572gikvuh.pt")
TEMP_DIR = os.path.join(BASE_DIR, "temp_workspace")

# 清理
if os.path.exists(TEMP_DIR):
    try:
        shutil.rmtree(TEMP_DIR)
    except Exception:
        pass
os.makedirs(TEMP_DIR, exist_ok=True)

# 线程池用于执行阻塞的 CLI 调用
executor = ThreadPoolExecutor(max_workers=4)

# 清理标志
shutdown_flag = threading.Event()


def cleanup_all_tasks():
    """清理所有运行中的任务"""
    print("\n🛡️ 正在关闭服务...")
    shutdown_flag.set()

    # 关闭线程池
    print("  关闭线程池...")
    executor.shutdown(wait=True, cancel_futures=True)


def signal_handler(signum, frame):
    """处理终止信号"""
    print(f"\n⚠️ 收到信号 {signum}，开始关闭...")
    cleanup_all_tasks()
    sys.exit(0)


# 注册信号处理器
if sys.platform != "win32":
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
else:
    # Windows 使用 CTRL_C_EVENT 和 CTRL_BREAK_EVENT
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

# 注册退出处理
atexit.register(cleanup_all_tasks)

# ================= FastAPI =================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,  # type: ignore
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=TEMP_DIR), name="files")


@app.get("/")
async def read_index():
    return FileResponse(os.path.join(BASE_DIR, "viewer.html"))


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """接收文件上传，同步执行推理，返回结果"""
    try:
        task_id = str(uuid.uuid4())[:8]
        task_dir = os.path.join(TEMP_DIR, task_id)
        input_dir = os.path.join(task_dir, "input")
        output_dir = os.path.join(task_dir, "output")
        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        file_path = os.path.join(input_dir, "input.jpg")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"🚀 [Task {task_id}] Running AI prediction...")

        # 在线程池中执行 CLI 调用，避免 SystemExit 影响主应用
        def run_prediction():
            """在独立线程中运行预测，捕获 SystemExit"""
            old_argv = sys.argv.copy()
            try:
                sys.argv = [
                    "predict",
                    "-i",
                    input_dir,
                    "-o",
                    output_dir,
                    "-c",
                    CHECKPOINT,
                ]
                # 动态导入避免模块级别的副作用
                from sharp.cli.predict import predict_cli

                predict_cli()
                return True, None
            except SystemExit as e:
                # SystemExit(0) 表示成功
                if e.code == 0 or e.code is None:
                    return True, None
                return False, f"Exit code: {e.code}"
            except Exception as e:
                import traceback

                return False, f"{str(e)}\n{traceback.format_exc()}"
            finally:
                sys.argv = old_argv

        # 在线程池中异步执行
        loop = asyncio.get_event_loop()
        success, error = await loop.run_in_executor(executor, run_prediction)

        if not success:
            print(f"⚠️ [Task {task_id}] Prediction Error: {error}")
            return JSONResponse(
                {"status": "error", "message": f"AI Generation Failed: {error}"},
                status_code=500,
            )

        print(f"✅ [Task {task_id}] AI prediction completed successfully")

        ply_files = [f for f in os.listdir(output_dir) if f.endswith(".ply")]
        if not ply_files:
            return JSONResponse(
                {"status": "error", "message": "No model generated."}, status_code=500
            )

        final_ply = os.path.join(task_dir, "output.ply")
        os.rename(os.path.join(output_dir, ply_files[0]), final_ply)

        download_url = f"/files/{task_id}/output.ply"
        return {"status": "success", "url": download_url}

    except Exception as e:
        import traceback

        traceback.print_exc()
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


if __name__ == "__main__":

    def open_browser():
        import time

        time.sleep(2)
        webbrowser.open("http://127.0.0.1:8000")

    threading.Thread(target=open_browser, daemon=True).start()

    print("🌍 Aether Engine Ready | Port 8000")
    print(f"📍 Using Python: {sys.executable}")
    print("⚠️  按 Ctrl+C 关闭服务")

    try:
        # workers=1 确保单线程运行,避免多进程环境冲突
        uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
    except KeyboardInterrupt:
        print("\n👋 用户中断，正在关闭...")
        cleanup_all_tasks()
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        cleanup_all_tasks()
        raise
