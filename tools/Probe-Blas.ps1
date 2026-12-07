[CmdletBinding()]
param(
    [string[]]$SearchRoot = @(
        'C:\A1softwave\msys2\ucrt64',
        'C:\A1softwave\msys2\mingw64',
        'C:\A1softwave\msys2\clang64'
    )
)

# Defaults are the MSYS2 prefixes on the probe machine; pass -SearchRoot for
# another installation. Development files only: a redistributable runtime DLL
# without a header or import library is not a usable link target.
$headerNames = @('cblas.h', 'cblas-openblas.h', 'openblas_config.h', 'mkl.h', 'blis.h')
$libraryPatterns = @('libopenblas*', 'libcblas*', 'libblas*', 'mkl_rt*', 'libblis*')

$found = New-Object System.Collections.Generic.List[string]
foreach ($root in $SearchRoot) {
    if (-not (Test-Path -LiteralPath $root)) {
        Write-Output "MISSING_ROOT=$root"
        continue
    }
    $include = Join-Path $root 'include'
    $lib = Join-Path $root 'lib'
    foreach ($name in $headerNames) {
        Get-ChildItem -LiteralPath $include -File -Filter $name -ErrorAction SilentlyContinue |
            ForEach-Object { $found.Add($_.FullName) }
    }
    foreach ($pattern in $libraryPatterns) {
        Get-ChildItem -LiteralPath $lib -File -Filter $pattern -ErrorAction SilentlyContinue |
            ForEach-Object { $found.Add($_.FullName) }
    }
}

$found | ForEach-Object { Write-Output "BLAS_DEV_FILE=$_" }
Write-Output "BLAS_DEV_FOUND=$($found.Count)"
if ($found.Count -eq 0) { exit 1 }
exit 0
