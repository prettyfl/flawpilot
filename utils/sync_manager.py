# 文件同步管理器
import os
import hashlib
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from threading import Lock

class FileChangeHandler(FileSystemEventHandler):
    def __init__(self, sync_manager):
        self.sync_manager = sync_manager
        self.lock = Lock()

    def on_modified(self, event):
        if not event.is_directory:
            with self.lock:
                self.sync_manager.queue_sync(event.src_path)

class SyncManager:
    def __init__(self, local_dir, remote_dir, sftp):
        self.local_dir = local_dir
        self.remote_dir = remote_dir
        self.sftp = sftp
        self.sync_queue = set()
        self.file_hashes = {}
        self.observer = Observer()
        self.handler = FileChangeHandler(self)
        self.lock = Lock()
        
    def start_monitoring(self):
        self.observer.schedule(self.handler, self.local_dir, recursive=True)
        self.observer.start()

    def stop_monitoring(self):
        self.observer.stop()
        self.observer.join()

    def queue_sync(self, file_path):
        with self.lock:
            self.sync_queue.add(file_path)

    def _get_file_hash(self, file_path):
        with open(file_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()

    def sync_files(self):
        with self.lock:
            current_queue = self.sync_queue.copy()
            self.sync_queue.clear()

        for local_path in current_queue:
            try:
                if not os.path.exists(local_path):
                    continue

                current_hash = self._get_file_hash(local_path)
                if local_path in self.file_hashes and self.file_hashes[local_path] == current_hash:
                    continue

                relative_path = os.path.relpath(local_path, self.local_dir)
                remote_path = os.path.join(self.remote_dir, relative_path)
                
                # 确保远程目录存在
                remote_dir = os.path.dirname(remote_path)
                try:
                    self.sftp.stat(remote_dir)
                except:
                    self.sftp.mkdir(remote_dir)

                self.sftp.put(local_path, remote_path)
                self.file_hashes[local_path] = current_hash
                print(f"Synced {local_path} to {remote_path}")

            except Exception as e:
                print(f"Error syncing {local_path}: {e}")
