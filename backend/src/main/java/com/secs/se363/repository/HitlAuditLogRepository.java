package com.secs.se363.repository;

import com.secs.se363.model.HitlAuditLogEntity;
import java.util.List;
import org.springframework.data.jpa.repository.JpaRepository;

public interface HitlAuditLogRepository extends JpaRepository<HitlAuditLogEntity, Long> {

    List<HitlAuditLogEntity> findTop200ByOrderByCreatedAtDescIdDesc();

    List<HitlAuditLogEntity> findByEntityTypeAndEntityIdOrderByCreatedAtDescIdDesc(String entityType, String entityId);
}
