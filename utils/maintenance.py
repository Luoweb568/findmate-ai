"""Backup, restore and data-retention helpers (P1 storage / privacy work).

Everything here keeps the P0 behaviour untouched: it only adds maintenance
operations that an administrator can trigger, plus a daily backup check.
"""
from __future__ import annotations

import shutil
import sqlite3
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import BACKUP_DIR, BACKUP_KEEP, RETENTION_DAYS, STORAGE_ROOT
from database import db
from utils import files as file_utils

DB_MEMBER = "data/findmate.db"


def _db_path() -> Path:
    """数据库路径按 database 模块实时取值，测试替换路径后无需重新导入。"""
    return db.DB_PATH


def _upload_dir() -> Path:
    return db.UPLOAD_DIR


# ------------------------------------------------------------------ backups
def backup_dir() -> Path:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    return BACKUP_DIR


def _backup_name(tag: Optional[str] = None) -> str:
    stamp = tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"findmate-backup-{stamp}.zip"


def backup_now(tag: Optional[str] = None, keep: int = BACKUP_KEEP,
               actor: str = "admin") -> Path:
    """Write the database and uploaded photos into one timestamped ZIP."""
    target_dir = backup_dir()
    archive = target_dir / _backup_name(tag)
    tmp_db = target_dir / f".tmp-{archive.stem}.db"
    try:
        if _db_path().exists():
            src = sqlite3.connect(_db_path())
            dst = sqlite3.connect(tmp_db)
            with dst:
                src.backup(dst)  # consistent copy even while the app is running
            src.close()
            dst.close()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            if tmp_db.exists():
                zf.write(tmp_db, DB_MEMBER)
            if _upload_dir().exists():
                for item in sorted(_upload_dir().glob("*")):
                    if item.is_file() and item.name != ".gitkeep":
                        zf.write(item, f"uploads/{item.name}")
    finally:
        tmp_db.unlink(missing_ok=True)
    prune_backups(keep)
    db.log_audit("backup", actor=actor,
                 detail=f"{archive.name} ({archive.stat().st_size} bytes)")
    return archive


def prune_backups(keep: int = BACKUP_KEEP) -> list[Path]:
    """Delete the oldest archives so that at most `keep` remain."""
    archives = sorted(backup_dir().glob("findmate-backup-*.zip"))
    if keep <= 0:
        return []
    removed = []
    for old in archives[:-keep]:
        try:
            old.unlink()
            removed.append(old)
        except OSError:
            pass
    return removed


def list_backups() -> list[dict]:
    rows = []
    for path in sorted(backup_dir().glob("findmate-backup-*.zip"), reverse=True):
        stat = path.stat()
        rows.append({
            "文件": path.name,
            "大小(KB)": round(stat.st_size / 1024, 1),
            "备份时间": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        })
    return rows


def daily_backup_if_due(actor: str = "system") -> Optional[Path]:
    """Create one backup per day; returns None when today's backup already exists."""
    today = datetime.now().strftime("%Y%m%d")
    if any(p.name.startswith(f"findmate-backup-{today}") for p in backup_dir().glob("*.zip")):
        return None
    return backup_now(actor=actor)


def restore_backup(archive: Path | str, actor: str = "admin") -> tuple[int, int]:
    """Restore database and photos from a ZIP written by :func:`backup_now`.

    Returns ``(报告数, 已结案报告数)`` after the restore.
    """
    archive = Path(archive)
    if not archive.exists():
        raise FileNotFoundError(archive)
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        if DB_MEMBER not in names:
            raise ValueError("备份文件缺少 data/findmate.db")
        _db_path().parent.mkdir(parents=True, exist_ok=True)
        _upload_dir().mkdir(parents=True, exist_ok=True)
        tmp_db = _db_path().with_suffix(".restore.tmp")
        tmp_db.write_bytes(zf.read(DB_MEMBER))
        shutil.move(str(tmp_db), _db_path())
        for name in names:
            if name.startswith("uploads/") and not name.endswith("/"):
                (_upload_dir() / Path(name).name).write_bytes(zf.read(name))
    items = db.count_items()
    resolved = len([r for r in db.list_items(status="resolved")])
    db.log_audit("restore", actor=actor, detail=f"{archive.name}（{items} 条报告）")
    return items, resolved


# ---------------------------------------------------------------- retention
def delete_report(item_id: int, actor: str = "admin") -> bool:
    """Permanently delete one report, its photo and its matches."""
    item = db.get_item(item_id)
    if not item:
        return False
    file_utils.remove_image(item["image_path"])
    db.delete_item(item_id)
    db.log_audit("delete", actor=actor, item_id=item_id, detail="管理员删除报告")
    return True


def anonymize_report(item_id: int, actor: str = "admin") -> bool:
    """Strip contact details and the photo while keeping the report itself."""
    image_path = db.anonymize_item(item_id, actor=actor)
    if image_path is None and db.get_item(item_id) is None:
        return False
    file_utils.remove_image(image_path)
    return True


def purge_expired(days: int = RETENTION_DAYS, mode: str = "anonymize",
                  actor: str = "admin") -> dict:
    """Handle resolved reports older than the retention window.

    mode="anonymize" 保留报告结构，仅清除联系方式与照片；
    mode="delete"    彻底删除报告及其配对。
    """
    if mode not in {"anonymize", "delete"}:
        raise ValueError(mode)
    rows = db.resolved_before(days)
    for item in rows:
        if mode == "delete":
            delete_report(item["id"], actor=actor)
        else:
            anonymize_report(item["id"], actor=actor)
    db.log_audit("purge", actor=actor,
                 detail=f"mode={mode}, days={days}, 处理 {len(rows)} 条")
    return {"mode": mode, "days": days, "count": len(rows)}


def storage_paths() -> dict:
    return {
        "storage_root": str(STORAGE_ROOT),
        "database": str(_db_path()),
        "uploads": str(_upload_dir()),
        "backups": str(backup_dir()),
    }


if __name__ == "__main__":  # 供 Windows 计划任务／命令行调用
    import argparse

    parser = argparse.ArgumentParser(description="FindMate AI 备份与保留期维护")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backup", help="立即备份数据库与上传图片")
    sub.add_parser("list", help="列出已有备份")
    p_restore = sub.add_parser("restore", help="按备份文件恢复")
    p_restore.add_argument("archive")
    p_purge = sub.add_parser("purge", help="处理超过保留期的结案报告")
    p_purge.add_argument("--days", type=int, default=RETENTION_DAYS)
    p_purge.add_argument("--mode", choices=["anonymize", "delete"], default="anonymize")
    args = parser.parse_args()

    db.init_db()
    if args.cmd == "backup":
        print("已备份:", backup_now())
    elif args.cmd == "list":
        for row in list_backups():
            print(row["备份时间"], row["文件"], f"{row['大小(KB)']} KB")
    elif args.cmd == "restore":
        print("已恢复: 报告 %d 条，结案 %d 条" % restore_backup(args.archive))
    elif args.cmd == "purge":
        result = purge_expired(args.days, args.mode)
        print(f"已处理 {result['count']} 条（{result['mode']}, {result['days']} 天）")
