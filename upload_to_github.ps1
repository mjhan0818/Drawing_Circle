$ErrorActionPreference = "Stop"

$owner = "mjhan0818"
$repo = "Drawing_Circle"
$branch = "main"
$token = $env:GITHUB_TOKEN

if ([string]::IsNullOrWhiteSpace($token)) {
    throw "GITHUB_TOKEN 환경변수가 없습니다. GitHub Personal Access Token을 환경변수로 설정한 뒤 다시 실행하세요."
}

$files = @(
    "README.md",
    ".gitignore",
    "requirements.txt",
    "circle_tuner.py"
)

$headers = @{
    Authorization = "Bearer $token"
    Accept = "application/vnd.github+json"
    "X-GitHub-Api-Version" = "2022-11-28"
}

foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file)) {
        Write-Host "건너뜀: $file 파일이 없습니다."
        continue
    }

    $bytes = [System.IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $file))
    $content = [Convert]::ToBase64String($bytes)
    $encodedPath = [System.Uri]::EscapeDataString($file).Replace("%2F", "/")
    $uri = "https://api.github.com/repos/$owner/$repo/contents/$encodedPath"

    $sha = $null
    try {
        $existing = Invoke-RestMethod -Method Get -Uri "${uri}?ref=$branch" -Headers $headers
        $sha = $existing.sha
    } catch {
        $sha = $null
    }

    $body = @{
        message = "Update $file"
        content = $content
        branch = $branch
    }

    if ($sha) {
        $body.sha = $sha
    }

    $json = $body | ConvertTo-Json -Depth 5
    Invoke-RestMethod -Method Put -Uri $uri -Headers $headers -Body $json -ContentType "application/json" | Out-Null
    Write-Host "업로드 완료: $file"
}

Write-Host "전체 업로드 완료: https://github.com/$owner/$repo"
