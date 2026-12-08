function(vm_set_catch_labels test_list labels)
    if(DEFINED ${test_list} AND NOT "${${test_list}}" STREQUAL "")
        set_tests_properties(${${test_list}} PROPERTIES
            LABELS "${labels}"
            # Catch2 also returns 4 for four failed assertions. Recognize the
            # single-case skip summary emitted by a discovered Catch2 test.
            SKIP_REGULAR_EXPRESSION "test cases: *1 *\\| *1 skipped"
        )
    endif()
endfunction()

vm_set_catch_labels(vm_vibemaquis_ordinary_tests "ordinary")
vm_set_catch_labels(vm_vibemaquis_exhaustive_tests "manual")
vm_set_catch_labels(vm_vibemaquis_slow_tests "manual")
vm_set_catch_labels(vm_vibemaquis_setup_scale_tests "manual")
vm_set_catch_labels(vm_frontend_tests "ordinary")
vm_set_catch_labels(vm_wigner_tests "ordinary")
