package com.secs.se363.controller;

import com.secs.se363.dto.HitlApiDtos.HitlReviewRequest;
import com.secs.se363.dto.HitlApiDtos.HitlReviewResponse;
import com.secs.se363.dto.HitlApiDtos.IngestResult;
import com.secs.se363.dto.HitlApiDtos.PredictionEventResponse;
import com.secs.se363.dto.PredictionContractDtos.PredictionEventRequest;
import com.secs.se363.model.HitlEnums;
import com.secs.se363.service.PredictionHitlService;
import jakarta.validation.Valid;
import java.util.List;
import org.springframework.data.domain.Page;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/v1/predictions")
public class PredictionController {

    private final PredictionHitlService service;

    public PredictionController(PredictionHitlService service) {
        this.service = service;
    }

    @PostMapping
    public ResponseEntity<PredictionEventResponse> ingest(@Valid @RequestBody PredictionEventRequest request) {
        IngestResult result = service.ingestPredictionEvent(request);
        HttpStatus status = result.created() ? HttpStatus.CREATED : HttpStatus.OK;
        return ResponseEntity.status(status).body(result.event());
    }

    @GetMapping
    public Page<PredictionEventResponse> list(
        @RequestParam(name = "triage_status", required = false) HitlEnums.TriageStatus triageStatus,
        @RequestParam(name = "review_state", required = false) HitlEnums.ReviewState reviewState,
        @RequestParam(name = "post_id", required = false) String postId,
        @RequestParam(name = "queue_only", defaultValue = "false") boolean queueOnly,
        @RequestParam(name = "page", defaultValue = "0") int page,
        @RequestParam(name = "size", defaultValue = "20") int size
    ) {
        return service.listEvents(triageStatus, reviewState, postId, queueOnly, page, size);
    }

    @GetMapping("/{eventId}")
    public PredictionEventResponse getOne(@PathVariable String eventId) {
        return service.getEvent(eventId);
    }

    @DeleteMapping("/{eventId}")
    public ResponseEntity<Void> deleteOne(
        @PathVariable String eventId,
        @RequestHeader(name = "X-Actor", required = false) String actor
    ) {
        service.deleteEvent(eventId, actor);
        return ResponseEntity.noContent().build();
    }

    @PostMapping("/{eventId}/reviews")
    public ResponseEntity<HitlReviewResponse> submitReview(
        @PathVariable String eventId,
        @Valid @RequestBody HitlReviewRequest request
    ) {
        return ResponseEntity.status(HttpStatus.CREATED).body(service.submitReview(eventId, request));
    }

    @GetMapping("/{eventId}/reviews")
    public List<HitlReviewResponse> listReviewsForEvent(@PathVariable String eventId) {
        return service.listReviewsForEvent(eventId);
    }
}
