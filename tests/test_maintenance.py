"""P1：外部存储、每日备份、保留期、删除／匿名化与审计日志。"""
from datetime import datetime, timedelta

import pytest

from database import db
from utils import files as files_module
from utils import maintenance


@pytest.fixture
def maint(isolated_db, monkeypatch):
    """把备份目录与图片目录一起隔离到临时目录。"""
    monkeypatch.setattr(maintenance, "BACKUP_DIR", isolated_db / "backups")
    monkeypatch.setattr(files_module, "UPLOAD_DIR", isolated_db / "uploads")
    monkeypatch.setattr(files_module, "STORAGE_ROOT", isolated_db)
    (isolated_db / "uploads").mkdir(exist_ok=True)
    return maintenance


def _add(kind="lost", name="黑色钱包", email="owner@example.com",
         phone="13800000000", image=None):
    return db.add_item(kind, name, "黑色皮质钱包，内有学生证", "Wallets & Bags",
                       "图书馆", "2026-12-01", image, "张三", email, None, phone)


def _pair_and_resolve():
    lost, found = _add("lost"), _add("found", name="深色钞票夹")
    with db.connect() as conn:
        conn.execute(
            """INSERT INTO matches (lost_id,found_id,semantic,score,created_at)
               VALUES (?,?,?,?,?)""",
            (lost, found, 0.81, 0.86, db._now()),
        )
        match_id = conn.execute("SELECT id FROM matches").fetchone()["id"]
    db.resolve_match(match_id)
    return lost, found, match_id


def test_backup_keeps_latest_seven(maint):
    _add()
    for day in range(1, 10):
        maint.backup_now(tag=f"202601{day:02d}-000000")
    names = sorted(p.name for p in maint.backup_dir().glob("findmate-backup-*.zip"))
    assert len(names) == 7
    assert names[-1] == "findmate-backup-20260109-000000.zip"
    assert names[0] == "findmate-backup-20260103-000000.zip"


def test_restore_brings_back_the_backup_state(maint):
    lost, found, _ = _pair_and_resolve()
    archive = maint.backup_now(tag="20260101-000000")

    db.delete_item(found)  # 破坏数据后再恢复
    assert db.count_items() == 1

    items, resolved = maint.restore_backup(archive)
    assert (items, resolved) == (2, 2)
    assert db.get_item(lost)["status"] == "resolved"
    assert db.get_item(found)["status"] == "resolved"


def test_anonymize_clears_contact_details_and_photo(maint, isolated_db):
    photo = isolated_db / "uploads" / "photo.png"
    photo.write_bytes(b"fake-image")
    item_id = _add(image="uploads/photo.png")

    assert maint.anonymize_report(item_id) is True

    item = db.get_item(item_id)
    assert item["contact_name"] == ""
    assert item["contact_email"] == ""
    assert item["contact_number"] == ""
    assert item["image_path"] is None
    assert not photo.exists()
    assert any(r["action"] == "anonymize" and r["item_id"] == item_id
               for r in db.list_audit())


def test_purge_only_touches_expired_resolved_reports(maint):
    old_id, new_id = _add(name="旧记录"), _add(name="新记录")
    stamp_old = (datetime.now() - timedelta(days=40)).isoformat(timespec="seconds")
    stamp_new = datetime.now().isoformat(timespec="seconds")
    with db.connect() as conn:
        conn.execute("UPDATE items SET status='resolved', resolved_at=? WHERE id=?",
                     (stamp_old, old_id))
        conn.execute("UPDATE items SET status='resolved', resolved_at=? WHERE id=?",
                     (stamp_new, new_id))

    result = maint.purge_expired(days=30, mode="delete")

    assert result["count"] == 1
    assert db.get_item(old_id) is None
    assert db.get_item(new_id) is not None


def test_audit_records_resolve_reopen_and_delete(maint):
    lost, found, match_id = _pair_and_resolve()
    db.reopen_item(lost, actor="tester")
    maint.delete_report(found, actor="tester")

    rows = db.list_audit()
    actions = [r["action"] for r in rows]
    assert actions[:3] == ["delete", "reopen", "resolve"]
    assert all(r["actor"] == "tester" for r in rows[:2])
    assert rows[2]["match_id"] == match_id


def test_daily_backup_runs_at_most_once_per_day(maint):
    _add()
    first = maint.daily_backup_if_due()
    second = maint.daily_backup_if_due()

    assert first is not None and first.exists()
    assert second is None
    assert len(list(maint.backup_dir().glob("findmate-backup-*.zip"))) == 1
