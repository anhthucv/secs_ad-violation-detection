package com.secs.se363.controller;

import com.secs.se363.dto.HitlApiDtos.AuditLogResponse;
import com.secs.se363.dto.HitlApiDtos.DashboardStatsResponse;
import com.secs.se363.service.PredictionHitlService;
import java.util.List;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/v1")
public class AuditLogController {

    private final PredictionHitlService service;

    public AuditLogController(PredictionHitlService service) {
        this.service = service;
    }

    @GetMapping("/audit-logs")
    public List<AuditLogResponse> listAuditLogs(
        @RequestParam(name = "entity_type", required = false) String entityType,
        @RequestParam(name = "entity_id", required = false) String entityId
    ) {
        return service.listAuditLogs(entityType, entityId);
    }

    @GetMapping("/stats")
    public DashboardStatsResponse stats() {
        return service.getStats();
    }
}
